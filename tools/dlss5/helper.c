// ROSEMARY_DLSS5: runs NVIDIA's DLSS 5 (neural rendering), of which there is only a
// Windows library, under Wine for Rosemary. It is asked for as any game would: through the
// driver's own nvngx.dll, which checks NVIDIA's signature and loads the library.
//
// helper.exe <file> <width> <height>: the file is shared memory of four pictures one after
// another, four bytes a pixel: colour, motion, depth, and what is painted. For each byte
// read, 1 if the picture has nothing to do with the last, it paints one, and writes a byte
// back: 1 if that went well. Before the first it writes one to say whether it can at all.
// What it has to say goes to standard error. crates/metal/src/neural.rs is the other side.
#define VK_NO_PROTOTYPES
#include <windows.h>
#include <io.h>
#include <fcntl.h>
#include <stdio.h>
#include <vulkan/vulkan.h>

typedef unsigned Result;
typedef struct {
    const wchar_t *const *paths;
    unsigned count;
    void *internal, *log;
    int level;
    unsigned char only_log;
} CommonInfo;
typedef struct {
    VkImageView view;
    VkImage image;
    VkImageSubresourceRange range;
    VkFormat format;
    unsigned width, height;
    int kind;
    unsigned char writable;
} Resource;

enum { NEURAL_RENDERING = 18, LIGHT_NETWORK = 2, SDK_VERSION = 0x15 };
// Rosemary's, as in crates/metal/src/dlss.rs.
static const char PROJECT[] = "6f0c3b1e-5d0f-4c7e-9a58-2b7de1c4a913";
#define ALL VK_PIPELINE_STAGE_ALL_COMMANDS_BIT
#define GENERAL VK_IMAGE_LAYOUT_GENERAL

static PFN_vkGetInstanceProcAddr instance_proc;
static PFN_vkGetDeviceProcAddr device_proc;
static VkInstance instance;
static VkPhysicalDevice physical;
static VkDevice device;
#define INSTANCE(name) PFN_##name name = (PFN_##name)instance_proc(instance, #name)
#define DEVICE(name) PFN_##name name = (PFN_##name)device_proc(device, #name)

static void answer(unsigned char well) {
    _write(1, &well, 1);
}
static void fail(const char *what, unsigned result) {
    fprintf(stderr, "DLSS 5: %s failed with %#x\n", what, result);
    answer(0);
    exit(1);
}
static int failed(Result result) {
    return (result & 0xfff00000) == 0xbad00000;
}

// NGX's parameters are a C++ object, whose overloads Microsoft's compiler lays out from
// the last to the first.
static void **methods(void *object) {
    return *(void ***)object;
}
static void set_int(void *p, const char *name, int value) {
    ((void (*)(void *, const char *, int))methods(p)[3])(p, name, value);
}
static void set_unsigned(void *p, const char *name, unsigned value) {
    ((void (*)(void *, const char *, unsigned))methods(p)[4])(p, name, value);
}
static void set_float(void *p, const char *name, float value) {
    ((void (*)(void *, const char *, float))methods(p)[6])(p, name, value);
}
static void set_resource(void *p, const char *name, Resource *value) {
    ((void (*)(void *, const char *, void *))methods(p)[0])(p, name, value);
}
static int get_int(void *p, const char *name) {
    int value = 0;
    Result result = ((Result(*)(void *, const char *, int *))methods(p)[11])(p, name, &value);
    return failed(result) ? 0 : value;
}

static unsigned memory_type(unsigned bits, VkFlags wanted) {
    INSTANCE(vkGetPhysicalDeviceMemoryProperties);
    VkPhysicalDeviceMemoryProperties all;
    vkGetPhysicalDeviceMemoryProperties(physical, &all);
    for (unsigned i = 0; i < all.memoryTypeCount; i++)
        if (bits >> i & 1 && (all.memoryTypes[i].propertyFlags & wanted) == wanted)
            return i;
    fail("finding memory", bits);
    return 0;
}

static Resource make_image(VkFormat format, unsigned width, unsigned height, int writable) {
    DEVICE(vkCreateImage);
    DEVICE(vkGetImageMemoryRequirements);
    DEVICE(vkAllocateMemory);
    DEVICE(vkBindImageMemory);
    DEVICE(vkCreateImageView);
    Resource made = {.format = format, .width = width, .height = height, .writable = writable};
    made.range = (VkImageSubresourceRange){VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkImageCreateInfo info = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = format;
    info.extent = (VkExtent3D){width, height, 1};
    info.mipLevels = info.arrayLayers = 1;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                 VK_IMAGE_USAGE_SAMPLED_BIT | (writable ? VK_IMAGE_USAGE_STORAGE_BIT : 0);
    VkResult result = vkCreateImage(device, &info, 0, &made.image);
    if (result) fail("making a picture", result);
    VkMemoryRequirements needs;
    vkGetImageMemoryRequirements(device, made.image, &needs);
    VkMemoryAllocateInfo allocate = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, 0, needs.size,
        memory_type(needs.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
    VkDeviceMemory memory;
    result = vkAllocateMemory(device, &allocate, 0, &memory);
    if (result) fail("allocating a picture", result);
    vkBindImageMemory(device, made.image, memory, 0);
    VkImageViewCreateInfo view = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, 0, 0, made.image,
        VK_IMAGE_VIEW_TYPE_2D, format, {0}, made.range};
    vkCreateImageView(device, &view, 0, &made.view);
    return made;
}

// The shared memory itself, for the device to read and write.
static VkBuffer import(void *at, size_t size) {
    DEVICE(vkCreateBuffer);
    DEVICE(vkGetBufferMemoryRequirements);
    DEVICE(vkAllocateMemory);
    DEVICE(vkBindBufferMemory);
    DEVICE(vkGetMemoryHostPointerPropertiesEXT);
    VkExternalMemoryHandleTypeFlagBits host = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    VkMemoryHostPointerPropertiesEXT able = {VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
    VkResult result = vkGetMemoryHostPointerPropertiesEXT(device, host, at, &able);
    if (result) fail("sharing memory", result);
    VkExternalMemoryBufferCreateInfo external = {
        VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, 0, host};
    VkBufferCreateInfo info = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &external, 0, size,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    VkBuffer buffer;
    vkCreateBuffer(device, &info, 0, &buffer);
    VkMemoryRequirements needs;
    vkGetBufferMemoryRequirements(device, buffer, &needs);
    VkImportMemoryHostPointerInfoEXT from = {
        VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT, 0, host, at};
    VkMemoryAllocateInfo allocate = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &from, size,
        memory_type(needs.memoryTypeBits & able.memoryTypeBits, 0)};
    VkDeviceMemory memory;
    result = vkAllocateMemory(device, &allocate, 0, &memory);
    if (result) fail("importing shared memory", result);
    result = vkBindBufferMemory(device, buffer, memory, 0);
    if (result) fail("binding shared memory", result);
    return buffer;
}

int main(int count, char **arguments) {
    if (count != 4) return 2;
    _setmode(0, _O_BINARY);
    _setmode(1, _O_BINARY);
    unsigned width = atoi(arguments[2]), height = atoi(arguments[3]);
    size_t plane = (size_t)width * height * 4;
    HANDLE file = CreateFileA(arguments[1], GENERIC_READ | GENERIC_WRITE,
        FILE_SHARE_READ | FILE_SHARE_WRITE, 0, OPEN_EXISTING, 0, 0);
    HANDLE mapping = file == INVALID_HANDLE_VALUE ? 0 : CreateFileMappingA(file, 0, PAGE_READWRITE, 0, 0, 0);
    void *shared = mapping ? MapViewOfFile(mapping, FILE_MAP_ALL_ACCESS, 0, 0, 0) : 0;
    if (!shared) fail("opening shared memory", GetLastError());
    size_t size = GetFileSize(file, 0);

    HMODULE vulkan = LoadLibraryA("vulkan-1.dll");
    HMODULE ngx = LoadLibraryA("nvngx.dll");
    if (!vulkan || !ngx) fail("loading Vulkan and NGX", GetLastError());
    instance_proc = (void *)GetProcAddress(vulkan, "vkGetInstanceProcAddr");
    INSTANCE(vkCreateInstance);
    VkApplicationInfo application = {VK_STRUCTURE_TYPE_APPLICATION_INFO, 0, "Rosemary", 1,
        "Rosemary", 1, VK_API_VERSION_1_3};
    VkInstanceCreateInfo instance_info = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, 0, 0, &application};
    VkResult result = vkCreateInstance(&instance_info, 0, &instance);
    if (result) fail("vkCreateInstance", result);
    device_proc = (void *)instance_proc(instance, "vkGetDeviceProcAddr");
    INSTANCE(vkEnumeratePhysicalDevices);
    INSTANCE(vkGetPhysicalDeviceProperties);
    INSTANCE(vkGetPhysicalDeviceFeatures2);
    INSTANCE(vkCreateDevice);
    VkPhysicalDevice found[8];
    unsigned devices = 8;
    vkEnumeratePhysicalDevices(instance, &devices, found);
    for (unsigned i = 0; i < devices && !physical; i++) {
        VkPhysicalDeviceProperties told;
        vkGetPhysicalDeviceProperties(found[i], &told);
        if (told.vendorID == 0x10de) physical = found[i];
    }
    if (!physical) fail("finding an NVIDIA GPU", 0);
    const char *extensions[] = {"VK_NVX_binary_import", "VK_NVX_image_view_handle",
        "VK_KHR_push_descriptor", "VK_EXT_external_memory_host"};
    VkPhysicalDeviceVulkan12Features more = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceFeatures2 features = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &more};
    vkGetPhysicalDeviceFeatures2(physical, &features);
    float priority = 1;
    // The first family of NVIDIA's does all kinds of work.
    VkDeviceQueueCreateInfo queues = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, 0, 0, 0, 1, &priority};
    VkDeviceCreateInfo device_info = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &features, 0, 1, &queues,
        0, 0, 4, extensions};
    result = vkCreateDevice(physical, &device_info, 0, &device);
    if (result) fail("vkCreateDevice", result);

    DEVICE(vkGetDeviceQueue);
    DEVICE(vkCreateCommandPool);
    DEVICE(vkAllocateCommandBuffers);
    DEVICE(vkBeginCommandBuffer);
    DEVICE(vkEndCommandBuffer);
    DEVICE(vkCreateFence);
    DEVICE(vkResetFences);
    DEVICE(vkWaitForFences);
    DEVICE(vkQueueSubmit);
    DEVICE(vkCmdPipelineBarrier);
    DEVICE(vkCmdCopyBufferToImage);
    DEVICE(vkCmdCopyImageToBuffer);
    DEVICE(vkCmdBlitImage);
    VkQueue queue;
    vkGetDeviceQueue(device, 0, 0, &queue);
    VkCommandPoolCreateInfo pool_info = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, 0,
        VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, 0};
    VkCommandPool pool;
    vkCreateCommandPool(device, &pool_info, 0, &pool);
    VkCommandBufferAllocateInfo commands_info = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, 0,
        pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VkCommandBuffer commands;
    vkAllocateCommandBuffers(device, &commands_info, &commands);
    VkCommandBufferBeginInfo begin = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VkSubmitInfo submit = {VK_STRUCTURE_TYPE_SUBMIT_INFO, 0, 0, 0, 0, 1, &commands};
    VkFenceCreateInfo fence_info = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence;
    vkCreateFence(device, &fence_info, 0, &fence);

    // Beside this program is the library, where it is to be looked for.
    wchar_t here[MAX_PATH];
    GetModuleFileNameW(0, here, MAX_PATH);
    *wcsrchr(here, L'\\') = 0;
    const wchar_t *paths[] = {here};
    CommonInfo common = {paths, 1};
    Result (*init)(const char *, int, const char *, const wchar_t *, VkInstance, VkPhysicalDevice,
        VkDevice, int, const CommonInfo *) = (void *)GetProcAddress(ngx, "NVSDK_NGX_VULKAN_Init_ProjectID");
    Result (*capabilities)(void **) = (void *)GetProcAddress(ngx, "NVSDK_NGX_VULKAN_GetCapabilityParameters");
    Result (*create)(VkDevice, VkCommandBuffer, int, void *, void **) =
        (void *)GetProcAddress(ngx, "NVSDK_NGX_VULKAN_CreateFeature1");
    Result (*evaluate)(VkCommandBuffer, void *, void *, void *) =
        (void *)GetProcAddress(ngx, "NVSDK_NGX_VULKAN_EvaluateFeature");
    if (!init || !capabilities || !create || !evaluate) fail("finding NGX's functions", 0);
    Result told = init(PROJECT, 0, "1.0", here, instance, physical, device, SDK_VERSION, &common);
    if (failed(told)) fail("starting NGX", told);
    void *parameters = 0;
    told = capabilities(&parameters);
    if (failed(told)) fail("asking NGX what there is", told);
    if (!get_int(parameters, "DLSSNR.Available"))
        fail("NGX having DLSS 5", get_int(parameters, "DLSSNR.FeatureInitResult"));

    VkFormat ten_bits = VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    Resource color = make_image(ten_bits, width, height, 0);
    Resource motion = make_image(VK_FORMAT_R16G16_SFLOAT, width, height, 0);
    Resource depth = make_image(VK_FORMAT_R32_SFLOAT, width, height, 0);
    Resource painted = make_image(VK_FORMAT_R16G16B16A16_SFLOAT, width, height, 1);
    Resource small = make_image(ten_bits, width, height, 0);
    VkBuffer buffer = import(shared, size);

    vkBeginCommandBuffer(commands, &begin);
    VkImage all[] = {color.image, motion.image, depth.image, painted.image, small.image};
    for (int i = 0; i < 5; i++) {
        VkImageMemoryBarrier fresh = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, 0, 0,
            VK_ACCESS_MEMORY_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED, GENERAL, VK_QUEUE_FAMILY_IGNORED,
            VK_QUEUE_FAMILY_IGNORED, all[i], color.range};
        vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, ALL, 0, 0, 0, 0, 0, 1, &fresh);
    }
    set_unsigned(parameters, "CreationNodeMask", 1);
    set_unsigned(parameters, "VisibilityNodeMask", 1);
    set_unsigned(parameters, "DLSSNR.Width", width);
    set_unsigned(parameters, "DLSSNR.Height", height);
    set_int(parameters, "DLSSNR.Hint.Render.Preset", LIGHT_NETWORK);
    void *feature = 0;
    told = create(device, commands, NEURAL_RENDERING, parameters, &feature);
    vkEndCommandBuffer(commands);
    if (failed(told)) fail("creating DLSS 5", told);
    vkQueueSubmit(queue, 1, &submit, fence);
    vkWaitForFences(device, 1, &fence, 1, ~0ull);

    set_resource(parameters, "DLSSNR.Color", &color);
    set_resource(parameters, "DLSSNR.MVec", &motion);
    set_resource(parameters, "DLSSNR.Depth", &depth);
    set_resource(parameters, "DLSSNR.Output", &painted);
    // As NVIDIA's own RTX Remix has them.
    set_float(parameters, "DLSSNR.Intensity", 1.0f);
    set_float(parameters, "DLSSNR.LocalToneStrength", 0.3f);
    set_float(parameters, "DLSSNR.LocalStructureStrength", 0.7f);
    set_float(parameters, "DLSSNR.MVecScaleX", 1.0f);
    set_float(parameters, "DLSSNR.MVecScaleY", 1.0f);
    set_int(parameters, "DLSSNR.Enabled", 1);
    set_int(parameters, "DLSSNR.DepthInverted", 1);
    answer(1);

    VkBufferImageCopy regions[4];
    for (int i = 0; i < 4; i++)
        regions[i] = (VkBufferImageCopy){plane * i, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0},
            {width, height, 1}};
    VkMemoryBarrier after = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, 0,
        VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
        VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
#define BARRIER() vkCmdPipelineBarrier(commands, ALL, ALL, 0, 1, &after, 0, 0, 0, 0)
    unsigned char reset;
    while (_read(0, &reset, 1) == 1) {
        vkBeginCommandBuffer(commands, &begin);
        for (int i = 0; i < 3; i++)
            vkCmdCopyBufferToImage(commands, buffer, all[i], GENERAL, 1, &regions[i]);
        BARRIER();
        set_int(parameters, "DLSSNR.Reset", reset);
        told = evaluate(commands, feature, parameters, 0);
        BARRIER();
        VkImageBlit whole = {{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {{0}, {width, height, 1}},
            {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {{0}, {width, height, 1}}};
        vkCmdBlitImage(commands, painted.image, GENERAL, small.image, GENERAL, 1, &whole, VK_FILTER_NEAREST);
        BARRIER();
        vkCmdCopyImageToBuffer(commands, small.image, GENERAL, buffer, 1, &regions[3]);
        BARRIER();
        vkEndCommandBuffer(commands);
        if (failed(told)) fail("painting with DLSS 5", told);
        vkResetFences(device, 1, &fence);
        result = vkQueueSubmit(queue, 1, &submit, fence);
        if (!result) result = vkWaitForFences(device, 1, &fence, 1, ~0ull);
        if (result) fail("the GPU's work", result);
        answer(1);
    }
    return 0;
}
