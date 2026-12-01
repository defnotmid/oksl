// Headless Vulkan 1.3 twin of tools/metal_push: verifies Layout.Oplat SPIR-V
// modules on a real Vulkan driver (RADV, lavapipe, ...) directly via
// vendor:vulkan without any window, SDL, or gpu/ dependency.
//
//     VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json odin run tools/vk_push
//     odin run tools/vk_push -- -icd /usr/share/vulkan/icd.d/lvp_icd.json
package vk_push

import "base:runtime"
import "core:dynlib"
import "core:fmt"
import "core:math"
import "core:os"
import "core:slice"
import "core:strings"
import "core:time"
import vk "vendor:vulkan"
import oksl "../.."

when ODIN_OS == .Windows {
	LOADER :: "vulkan-1.dll"
} else {
	LOADER :: "libvulkan.so.1"
}

VALIDATION_LAYER :: "VK_LAYER_KHRONOS_validation"
MAX_TEXTURES :: 4096
PUSH_SIZE :: 128

Vk_Ctx :: struct {
	lib:               dynlib.Library,
	instance:          vk.Instance,
	messenger:         vk.DebugUtilsMessengerEXT,
	physical:          vk.PhysicalDevice,
	device:            vk.Device,
	queue:             vk.Queue,
	family:            u32,
	cmd_pool:          vk.CommandPool,
	cmd:               vk.CommandBuffer,
	fence:             vk.Fence,
	layout:            vk.PipelineLayout,
	set_layout:        vk.DescriptorSetLayout,
	set_pool:          vk.DescriptorPool,
	set:               vk.DescriptorSet,
	samplers:          [8]vk.Sampler,
	zero_tex:          Vk_Img,
	memory:            vk.PhysicalDeviceMemoryProperties,
	device_name:       string,
	name_storage:      [vk.MAX_PHYSICAL_DEVICE_NAME_SIZE]u8,
	validation_errors: int,
}

Vk_Buf :: struct {
	buf:  vk.Buffer,
	mem:  vk.DeviceMemory,
	addr: u64,
	cpu:  rawptr,
	size: int,
}

Vk_Img :: struct {
	image:      vk.Image,
	view:       vk.ImageView,
	mem:        vk.DeviceMemory,
	format:     vk.Format,
	aspect:     vk.ImageAspectFlags,
	w, h:       int,
	layers:     int,
	levels:     int,
}

@(private = "file")
debug_callback :: proc "system" (
	severity: vk.DebugUtilsMessageSeverityFlagsEXT,
	types: vk.DebugUtilsMessageTypeFlagsEXT,
	data: ^vk.DebugUtilsMessengerCallbackDataEXT,
	user: rawptr,
) -> b32 {
	context = runtime.default_context()
	ctx := (^Vk_Ctx)(user)
	if .ERROR in severity {
		ctx.validation_errors += 1
		fmt.eprintln("vk_push validation error:", data.pMessage)
	} else if .WARNING in severity {
		fmt.eprintln("vk_push validation warning:", data.pMessage)
	}
	return false
}

vk_must :: proc(r: vk.Result, what: string) -> bool {
	if r != .SUCCESS {
		fmt.eprintfln("vk_push: %s failed: %v", what, r)
		return false
	}
	return true
}

has_layer :: proc(name: string) -> bool {
	n: u32
	vk.EnumerateInstanceLayerProperties(&n, nil)
	layers := make([]vk.LayerProperties, n, context.temp_allocator)
	vk.EnumerateInstanceLayerProperties(&n, raw_data(layers))
	for &l in layers {
		if string(cstring(&l.layerName[0])) == name {
			return true
		}
	}
	return false
}

has_instance_ext :: proc(name: string) -> bool {
	n: u32
	vk.EnumerateInstanceExtensionProperties(nil, &n, nil)
	exts := make([]vk.ExtensionProperties, n, context.temp_allocator)
	vk.EnumerateInstanceExtensionProperties(nil, &n, raw_data(exts))
	for &e in exts {
		if string(cstring(&e.extensionName[0])) == name {
			return true
		}
	}
	return false
}

Features :: struct {
	base: vk.PhysicalDeviceFeatures2,
	v12:  vk.PhysicalDeviceVulkan12Features,
	v13:  vk.PhysicalDeviceVulkan13Features,
}

query_features :: proc(physical: vk.PhysicalDevice, f: ^Features) {
	f.v13 = {sType = .PHYSICAL_DEVICE_VULKAN_1_3_FEATURES}
	f.v12 = {sType = .PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, pNext = &f.v13}
	f.base = {sType = .PHYSICAL_DEVICE_FEATURES_2, pNext = &f.v12}
	vk.GetPhysicalDeviceFeatures2(physical, &f.base)
}

missing_feature :: proc(f: ^Features) -> string {
	switch {
	case !f.v13.dynamicRendering:
		return "dynamicRendering"
	case !f.v13.synchronization2:
		return "synchronization2"
	case !f.v12.bufferDeviceAddress:
		return "bufferDeviceAddress"
	case !f.v12.scalarBlockLayout:
		return "scalarBlockLayout"
	case !f.v13.shaderTerminateInvocation:
		return "shaderTerminateInvocation"
	case !f.v12.runtimeDescriptorArray:
		return "runtimeDescriptorArray"
	case !f.v12.descriptorBindingPartiallyBound:
		return "descriptorBindingPartiallyBound"
	case !f.v12.descriptorBindingSampledImageUpdateAfterBind:
		return "descriptorBindingSampledImageUpdateAfterBind"
	case !f.v12.descriptorBindingStorageImageUpdateAfterBind:
		return "descriptorBindingStorageImageUpdateAfterBind"
	case !f.v12.descriptorBindingUpdateUnusedWhilePending:
		return "descriptorBindingUpdateUnusedWhilePending"
	}
	return ""
}

enable_features :: proc(f: ^Features) {
	f.v13 = {
		sType                     = .PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
		dynamicRendering          = true,
		synchronization2          = true,
		shaderTerminateInvocation = true,
	}
	f.v12 = {
		sType                                        = .PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
		pNext                                        = &f.v13,
		bufferDeviceAddress                          = true,
		scalarBlockLayout                            = true,
		runtimeDescriptorArray                       = true,
		descriptorBindingPartiallyBound              = true,
		descriptorBindingSampledImageUpdateAfterBind = true,
		descriptorBindingStorageImageUpdateAfterBind = true,
		descriptorBindingUpdateUnusedWhilePending    = true,
	}
	f.base = {
		sType = .PHYSICAL_DEVICE_FEATURES_2,
		pNext = &f.v12,
	}
}

find_queue_family :: proc(p: vk.PhysicalDevice) -> (u32, bool) {
	n: u32
	vk.GetPhysicalDeviceQueueFamilyProperties(p, &n, nil)
	fams := make([]vk.QueueFamilyProperties, n, context.temp_allocator)
	vk.GetPhysicalDeviceQueueFamilyProperties(p, &n, raw_data(fams))
	want := vk.QueueFlags{.GRAPHICS, .COMPUTE}
	for f, i in fams {
		if want <= f.queueFlags {
			return u32(i), true
		}
	}
	return 0, false
}

find_mem_type :: proc(ctx: ^Vk_Ctx, bits: u32, want, prefer: vk.MemoryPropertyFlags) -> (u32, bool) {
	found := u32(0)
	ok := false
	for i in 0 ..< ctx.memory.memoryTypeCount {
		if bits & (1 << i) == 0 {
			continue
		}
		flags := ctx.memory.memoryTypes[i].propertyFlags
		if want + prefer <= flags {
			return i, true
		}
		if !ok && want <= flags {
			found = i
			ok = true
		}
	}
	return found, ok
}

ctx_init :: proc(ctx: ^Vk_Ctx, device_filter: string) -> bool {
	lib, ok := dynlib.load_library(LOADER)
	if !ok {
		fmt.eprintfln("vk_push: failed to load %s", LOADER)
		return false
	}
	ctx.lib = lib
	get_proc, found := dynlib.symbol_address(lib, "vkGetInstanceProcAddr")
	if !found {
		fmt.eprintln("vk_push: vkGetInstanceProcAddr not found")
		return false
	}
	vk.load_proc_addresses_global(get_proc)

	layers: [1]cstring
	exts: [1]cstring
	layer_count, ext_count: u32
	debug_utils := false
	if has_layer(VALIDATION_LAYER) && has_instance_ext(vk.EXT_DEBUG_UTILS_EXTENSION_NAME) {
		layers[0] = VALIDATION_LAYER
		layer_count = 1
		exts[0] = vk.EXT_DEBUG_UTILS_EXTENSION_NAME
		ext_count = 1
		debug_utils = true
	} else {
		fmt.println("vk_push: VK_LAYER_KHRONOS_validation not installed; running without validation layer")
	}

	app := vk.ApplicationInfo {
		sType      = .APPLICATION_INFO,
		apiVersion = vk.API_VERSION_1_3,
	}
	ici := vk.InstanceCreateInfo {
		sType                   = .INSTANCE_CREATE_INFO,
		pApplicationInfo        = &app,
		enabledLayerCount       = layer_count,
		ppEnabledLayerNames     = &layers[0] if layer_count > 0 else nil,
		enabledExtensionCount   = ext_count,
		ppEnabledExtensionNames = &exts[0] if ext_count > 0 else nil,
	}
	vk_must(vk.CreateInstance(&ici, nil, &ctx.instance), "vkCreateInstance") or_return
	vk.load_proc_addresses_instance(ctx.instance)

	if debug_utils {
		mci := vk.DebugUtilsMessengerCreateInfoEXT {
			sType           = .DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT,
			messageSeverity = {.WARNING, .ERROR},
			messageType     = {.GENERAL, .VALIDATION, .PERFORMANCE},
			pfnUserCallback = debug_callback,
			pUserData       = ctx,
		}
		vk_must(vk.CreateDebugUtilsMessengerEXT(ctx.instance, &mci, nil, &ctx.messenger), "CreateDebugUtilsMessengerEXT") or_return
	}

	n: u32
	vk_must(vk.EnumeratePhysicalDevices(ctx.instance, &n, nil), "EnumeratePhysicalDevices") or_return
	if n == 0 {
		fmt.eprintln("vk_push: no Vulkan physical devices found")
		return false
	}
	devs := make([]vk.PhysicalDevice, n, context.temp_allocator)
	vk_must(vk.EnumeratePhysicalDevices(ctx.instance, &n, raw_data(devs)), "EnumeratePhysicalDevices") or_return

	best := -1
	best_rank := max(int)
	last_missing := ""
	for p, i in devs {
		props: vk.PhysicalDeviceProperties
		vk.GetPhysicalDeviceProperties(p, &props)
		dname := string(cstring(&props.deviceName[0]))
		if device_filter != "" && !strings.contains(dname, device_filter) {
			continue
		}
		if props.apiVersion < vk.API_VERSION_1_3 {
			last_missing = "Vulkan 1.3 apiVersion"
			continue
		}
		f: Features
		query_features(p, &f)
		if m := missing_feature(&f); m != "" {
			last_missing = fmt.tprintf("%s (on %s)", m, dname)
			continue
		}
		if _, qok := find_queue_family(p); !qok {
			last_missing = fmt.tprintf("graphics+compute queue (on %s)", dname)
			continue
		}
		rank := 2
		#partial switch props.deviceType {
		case .DISCRETE_GPU:
			rank = 0
		case .INTEGRATED_GPU:
			rank = 1
		}
		if rank < best_rank {
			best = i
			best_rank = rank
		}
	}
	if best < 0 {
		if last_missing != "" {
			fmt.eprintfln("vk_push: missing required Vulkan feature: %s", last_missing)
		} else {
			fmt.eprintln("vk_push: no matching Vulkan 1.3 device")
		}
		return false
	}
	ctx.physical = devs[best]
	ctx.family, _ = find_queue_family(ctx.physical)
	props: vk.PhysicalDeviceProperties
	vk.GetPhysicalDeviceProperties(ctx.physical, &props)
	copy(ctx.name_storage[:], props.deviceName[:])
	ctx.device_name = string(cstring(&ctx.name_storage[0]))
	vk.GetPhysicalDeviceMemoryProperties(ctx.physical, &ctx.memory)

	v12_props := vk.PhysicalDeviceVulkan12Properties{sType = .PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES}
	p2 := vk.PhysicalDeviceProperties2{sType = .PHYSICAL_DEVICE_PROPERTIES_2, pNext = &v12_props}
	vk.GetPhysicalDeviceProperties2(ctx.physical, &p2)
	if MAX_TEXTURES > v12_props.maxPerStageDescriptorUpdateAfterBindSampledImages ||
	   MAX_TEXTURES > v12_props.maxDescriptorSetUpdateAfterBindSampledImages {
		fmt.eprintfln("vk_push: maxPerStageDescriptorUpdateAfterBindSampledImages < %d on %s", MAX_TEXTURES, ctx.device_name)
		return false
	}
	if MAX_TEXTURES > v12_props.maxPerStageDescriptorUpdateAfterBindStorageImages ||
	   MAX_TEXTURES > v12_props.maxDescriptorSetUpdateAfterBindStorageImages {
		fmt.eprintfln("vk_push: maxPerStageDescriptorUpdateAfterBindStorageImages < %d on %s", MAX_TEXTURES, ctx.device_name)
		return false
	}

	prio := f32(1)
	qci := vk.DeviceQueueCreateInfo {
		sType            = .DEVICE_QUEUE_CREATE_INFO,
		queueFamilyIndex = ctx.family,
		queueCount       = 1,
		pQueuePriorities = &prio,
	}
	fe: Features
	enable_features(&fe)
	dci := vk.DeviceCreateInfo {
		sType                = .DEVICE_CREATE_INFO,
		pNext                = &fe.base,
		queueCreateInfoCount = 1,
		pQueueCreateInfos    = &qci,
	}
	vk_must(vk.CreateDevice(ctx.physical, &dci, nil, &ctx.device), "vkCreateDevice") or_return
	vk.load_proc_addresses_device(ctx.device)
	vk.GetDeviceQueue(ctx.device, ctx.family, 0, &ctx.queue)

	pci := vk.CommandPoolCreateInfo {
		sType            = .COMMAND_POOL_CREATE_INFO,
		flags            = {.RESET_COMMAND_BUFFER, .TRANSIENT},
		queueFamilyIndex = ctx.family,
	}
	vk_must(vk.CreateCommandPool(ctx.device, &pci, nil, &ctx.cmd_pool), "CreateCommandPool") or_return
	cai := vk.CommandBufferAllocateInfo {
		sType              = .COMMAND_BUFFER_ALLOCATE_INFO,
		commandPool        = ctx.cmd_pool,
		level              = .PRIMARY,
		commandBufferCount = 1,
	}
	vk_must(vk.AllocateCommandBuffers(ctx.device, &cai, &ctx.cmd), "AllocateCommandBuffers") or_return
	fci := vk.FenceCreateInfo{sType = .FENCE_CREATE_INFO}
	vk_must(vk.CreateFence(ctx.device, &fci, nil, &ctx.fence), "CreateFence") or_return

	// Set 0: binding 0 sampled images (4096), binding 1 storage images (4096), binding 2 samplers (8).
	bindings := [3]vk.DescriptorSetLayoutBinding {
		{binding = 0, descriptorType = .SAMPLED_IMAGE, descriptorCount = MAX_TEXTURES, stageFlags = {.VERTEX, .FRAGMENT, .COMPUTE}},
		{binding = 1, descriptorType = .STORAGE_IMAGE, descriptorCount = MAX_TEXTURES, stageFlags = {.VERTEX, .FRAGMENT, .COMPUTE}},
		{binding = 2, descriptorType = .SAMPLER, descriptorCount = 8, stageFlags = {.VERTEX, .FRAGMENT, .COMPUTE}},
	}
	tbl_flags :: vk.DescriptorBindingFlags{.PARTIALLY_BOUND, .UPDATE_AFTER_BIND, .UPDATE_UNUSED_WHILE_PENDING}
	bflags := [3]vk.DescriptorBindingFlags{tbl_flags, tbl_flags, {}}
	bfci := vk.DescriptorSetLayoutBindingFlagsCreateInfo {
		sType         = .DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
		bindingCount  = len(bflags),
		pBindingFlags = &bflags[0],
	}
	dslci := vk.DescriptorSetLayoutCreateInfo {
		sType        = .DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		pNext        = &bfci,
		flags        = {.UPDATE_AFTER_BIND_POOL},
		bindingCount = len(bindings),
		pBindings    = &bindings[0],
	}
	vk_must(vk.CreateDescriptorSetLayout(ctx.device, &dslci, nil, &ctx.set_layout), "CreateDescriptorSetLayout") or_return

	psizes := [3]vk.DescriptorPoolSize {
		{type = .SAMPLED_IMAGE, descriptorCount = MAX_TEXTURES},
		{type = .STORAGE_IMAGE, descriptorCount = MAX_TEXTURES},
		{type = .SAMPLER, descriptorCount = 8},
	}
	dpci := vk.DescriptorPoolCreateInfo {
		sType         = .DESCRIPTOR_POOL_CREATE_INFO,
		flags         = {.UPDATE_AFTER_BIND},
		maxSets       = 1,
		poolSizeCount = len(psizes),
		pPoolSizes    = &psizes[0],
	}
	vk_must(vk.CreateDescriptorPool(ctx.device, &dpci, nil, &ctx.set_pool), "CreateDescriptorPool") or_return

	dsai := vk.DescriptorSetAllocateInfo {
		sType              = .DESCRIPTOR_SET_ALLOCATE_INFO,
		descriptorPool     = ctx.set_pool,
		descriptorSetCount = 1,
		pSetLayouts        = &ctx.set_layout,
	}
	vk_must(vk.AllocateDescriptorSets(ctx.device, &dsai, &ctx.set), "AllocateDescriptorSets") or_return

	pcr := vk.PushConstantRange {
		stageFlags = {.VERTEX, .FRAGMENT, .COMPUTE},
		size       = PUSH_SIZE,
	}
	plci := vk.PipelineLayoutCreateInfo {
		sType                  = .PIPELINE_LAYOUT_CREATE_INFO,
		setLayoutCount         = 1,
		pSetLayouts            = &ctx.set_layout,
		pushConstantRangeCount = 1,
		pPushConstantRanges    = &pcr,
	}
	vk_must(vk.CreatePipelineLayout(ctx.device, &plci, nil, &ctx.layout), "CreatePipelineLayout") or_return

	// Create 8 OPLAT_SAMPLERS and write them to binding 2.
	smp_infos: [8]vk.DescriptorImageInfo
	for s, i in oksl.OPLAT_SAMPLERS {
		filt: vk.Filter = .LINEAR if s.filter == .Linear else .NEAREST
		sci := vk.SamplerCreateInfo {
			sType        = .SAMPLER_CREATE_INFO,
			magFilter    = filt,
			minFilter    = filt,
			mipmapMode   = .LINEAR,
			addressModeU = .REPEAT if s.wrap[0] == .Repeat else .CLAMP_TO_EDGE,
			addressModeV = .REPEAT if s.wrap[1] == .Repeat else .CLAMP_TO_EDGE,
			addressModeW = .CLAMP_TO_EDGE,
			maxLod       = vk.LOD_CLAMP_NONE,
		}
		vk_must(vk.CreateSampler(ctx.device, &sci, nil, &ctx.samplers[i]), "CreateSampler") or_return
		smp_infos[i] = {sampler = ctx.samplers[i]}
	}

	// Create 1x1 zero RGBA8 texture at slot 0 (and fill all 4096 binding 0 entries with it).
	zero_usage := vk.ImageUsageFlags{.SAMPLED, .TRANSFER_DST}
	ctx.zero_tex, ok = img_create(ctx, 1, 1, .R8G8B8A8_UNORM, {.COLOR}, zero_usage)
	if !ok {
		return false
	}
	record_begin(ctx) or_return
	barrier_img_init(ctx.cmd, &ctx.zero_tex)
	zero_clear: vk.ClearColorValue
	zr := vk.ImageSubresourceRange{aspectMask = {.COLOR}, levelCount = 1, layerCount = 1}
	vk.CmdClearColorImage(ctx.cmd, ctx.zero_tex.image, .GENERAL, &zero_clear, 1, &zr)
	barrier_all(ctx.cmd)
	submit_wait(ctx) or_return

	tex_infos := make([]vk.DescriptorImageInfo, MAX_TEXTURES, context.temp_allocator)
	for &ti in tex_infos {
		ti = {imageView = ctx.zero_tex.view, imageLayout = .GENERAL}
	}
	writes := [2]vk.WriteDescriptorSet {
		{sType = .WRITE_DESCRIPTOR_SET, dstSet = ctx.set, dstBinding = 0, descriptorCount = MAX_TEXTURES, descriptorType = .SAMPLED_IMAGE, pImageInfo = &tex_infos[0]},
		{sType = .WRITE_DESCRIPTOR_SET, dstSet = ctx.set, dstBinding = 2, descriptorCount = 8, descriptorType = .SAMPLER, pImageInfo = &smp_infos[0]},
	}
	vk.UpdateDescriptorSets(ctx.device, len(writes), &writes[0], 0, nil)
	return true
}

ctx_destroy :: proc(ctx: ^Vk_Ctx) {
	if ctx.device != nil {
		vk.DeviceWaitIdle(ctx.device)
		img_destroy(ctx, &ctx.zero_tex)
		for s in ctx.samplers {
			if s != 0 {
				vk.DestroySampler(ctx.device, s, nil)
			}
		}
		if ctx.fence != 0 {
			vk.DestroyFence(ctx.device, ctx.fence, nil)
		}
		if ctx.cmd_pool != 0 {
			vk.DestroyCommandPool(ctx.device, ctx.cmd_pool, nil)
		}
		if ctx.layout != 0 {
			vk.DestroyPipelineLayout(ctx.device, ctx.layout, nil)
		}
		if ctx.set_pool != 0 {
			vk.DestroyDescriptorPool(ctx.device, ctx.set_pool, nil)
		}
		if ctx.set_layout != 0 {
			vk.DestroyDescriptorSetLayout(ctx.device, ctx.set_layout, nil)
		}
		vk.DestroyDevice(ctx.device, nil)
	}
	if ctx.messenger != 0 {
		vk.DestroyDebugUtilsMessengerEXT(ctx.instance, ctx.messenger, nil)
	}
	if ctx.instance != nil {
		vk.DestroyInstance(ctx.instance, nil)
	}
	if ctx.lib != nil {
		dynlib.unload_library(ctx.lib)
	}
}

set_sampled_slot :: proc(ctx: ^Vk_Ctx, slot: int, img: ^Vk_Img) {
	info := vk.DescriptorImageInfo{imageView = img.view, imageLayout = .GENERAL}
	w := vk.WriteDescriptorSet {
		sType           = .WRITE_DESCRIPTOR_SET,
		dstSet          = ctx.set,
		dstBinding      = 0,
		dstArrayElement = u32(slot),
		descriptorCount = 1,
		descriptorType  = .SAMPLED_IMAGE,
		pImageInfo      = &info,
	}
	vk.UpdateDescriptorSets(ctx.device, 1, &w, 0, nil)
}

clear_sampled_slot :: proc(ctx: ^Vk_Ctx, slot: int) {
	set_sampled_slot(ctx, slot, &ctx.zero_tex)
}

set_storage_slot :: proc(ctx: ^Vk_Ctx, slot: int, img: ^Vk_Img) {
	info := vk.DescriptorImageInfo{imageView = img.view, imageLayout = .GENERAL}
	w := vk.WriteDescriptorSet {
		sType           = .WRITE_DESCRIPTOR_SET,
		dstSet          = ctx.set,
		dstBinding      = 1,
		dstArrayElement = u32(slot),
		descriptorCount = 1,
		descriptorType  = .STORAGE_IMAGE,
		pImageInfo      = &info,
	}
	vk.UpdateDescriptorSets(ctx.device, 1, &w, 0, nil)
}

buf_create :: proc(ctx: ^Vk_Ctx, size: int, host := true) -> (b: Vk_Buf, ok: bool) {
	b.size = max(size, 4)
	bci := vk.BufferCreateInfo {
		sType       = .BUFFER_CREATE_INFO,
		size        = vk.DeviceSize(b.size),
		usage       = {.SHADER_DEVICE_ADDRESS, .STORAGE_BUFFER, .INDEX_BUFFER, .TRANSFER_SRC, .TRANSFER_DST},
		sharingMode = .EXCLUSIVE,
	}
	vk_must(vk.CreateBuffer(ctx.device, &bci, nil, &b.buf), "CreateBuffer") or_return
	req: vk.MemoryRequirements
	vk.GetBufferMemoryRequirements(ctx.device, b.buf, &req)
	want: vk.MemoryPropertyFlags = {.HOST_VISIBLE, .HOST_COHERENT} if host else {.DEVICE_LOCAL}
	prefer: vk.MemoryPropertyFlags = {.HOST_CACHED} if host else {}
	mt, m_ok := find_mem_type(ctx, req.memoryTypeBits, want, prefer)
	if !m_ok {
		fmt.eprintln("vk_push: no suitable buffer memory type")
		return
	}
	mafi := vk.MemoryAllocateFlagsInfo{sType = .MEMORY_ALLOCATE_FLAGS_INFO, flags = {.DEVICE_ADDRESS}}
	mai := vk.MemoryAllocateInfo {
		sType           = .MEMORY_ALLOCATE_INFO,
		pNext           = &mafi,
		allocationSize  = req.size,
		memoryTypeIndex = mt,
	}
	vk_must(vk.AllocateMemory(ctx.device, &mai, nil, &b.mem), "AllocateMemory (buf)") or_return
	vk_must(vk.BindBufferMemory(ctx.device, b.buf, b.mem, 0), "BindBufferMemory") or_return
	if host {
		vk_must(vk.MapMemory(ctx.device, b.mem, 0, vk.DeviceSize(b.size), {}, &b.cpu), "MapMemory") or_return
	}
	bdai := vk.BufferDeviceAddressInfo{sType = .BUFFER_DEVICE_ADDRESS_INFO, buffer = b.buf}
	b.addr = u64(vk.GetBufferDeviceAddress(ctx.device, &bdai))
	ok = true
	return
}

buf_create_bytes :: proc(ctx: ^Vk_Ctx, data: []u8) -> (b: Vk_Buf, ok: bool) {
	b = buf_create(ctx, len(data), true) or_return
	if len(data) > 0 {
		copy(([^]u8)(b.cpu)[:len(data)], data)
	}
	return b, true
}

buf_destroy :: proc(ctx: ^Vk_Ctx, b: ^Vk_Buf) {
	if b.buf != 0 {
		vk.DestroyBuffer(ctx.device, b.buf, nil)
	}
	if b.mem != 0 {
		vk.FreeMemory(ctx.device, b.mem, nil)
	}
	b^ = {}
}

img_create :: proc(
	ctx: ^Vk_Ctx,
	w, h: int,
	format: vk.Format,
	aspect: vk.ImageAspectFlags,
	usage: vk.ImageUsageFlags,
	levels := 1,
	layers := 0,
) -> (img: Vk_Img, ok: bool) {
	img.format = format
	img.aspect = aspect
	img.w = w
	img.h = h
	img.levels = levels
	img.layers = layers
	actual_layers := u32(max(layers, 1))
	ici := vk.ImageCreateInfo {
		sType         = .IMAGE_CREATE_INFO,
		imageType     = .D2,
		format        = format,
		extent        = {u32(w), u32(h), 1},
		mipLevels     = u32(levels),
		arrayLayers   = actual_layers,
		samples       = {._1},
		tiling        = .OPTIMAL,
		usage         = usage,
		sharingMode   = .EXCLUSIVE,
		initialLayout = .UNDEFINED,
	}
	vk_must(vk.CreateImage(ctx.device, &ici, nil, &img.image), "CreateImage") or_return
	req: vk.MemoryRequirements
	vk.GetImageMemoryRequirements(ctx.device, img.image, &req)
	mt, m_ok := find_mem_type(ctx, req.memoryTypeBits, {.DEVICE_LOCAL}, {})
	if !m_ok {
		fmt.eprintln("vk_push: no suitable image memory type")
		return
	}
	mai := vk.MemoryAllocateInfo {
		sType           = .MEMORY_ALLOCATE_INFO,
		allocationSize  = req.size,
		memoryTypeIndex = mt,
	}
	vk_must(vk.AllocateMemory(ctx.device, &mai, nil, &img.mem), "AllocateMemory (img)") or_return
	vk_must(vk.BindImageMemory(ctx.device, img.image, img.mem, 0), "BindImageMemory") or_return
	vci := vk.ImageViewCreateInfo {
		sType            = .IMAGE_VIEW_CREATE_INFO,
		image            = img.image,
		viewType         = .D2_ARRAY if layers > 0 else .D2,
		format           = format,
		subresourceRange = {aspectMask = aspect, levelCount = u32(levels), layerCount = actual_layers},
	}
	vk_must(vk.CreateImageView(ctx.device, &vci, nil, &img.view), "CreateImageView") or_return
	ok = true
	return
}

img_destroy :: proc(ctx: ^Vk_Ctx, img: ^Vk_Img) {
	if img.view != 0 {
		vk.DestroyImageView(ctx.device, img.view, nil)
	}
	if img.image != 0 {
		vk.DestroyImage(ctx.device, img.image, nil)
	}
	if img.mem != 0 {
		vk.FreeMemory(ctx.device, img.mem, nil)
	}
	img^ = {}
}

barrier_img_init :: proc(cmd: vk.CommandBuffer, img: ^Vk_Img) {
	ib := vk.ImageMemoryBarrier2 {
		sType               = .IMAGE_MEMORY_BARRIER_2,
		dstStageMask        = {.ALL_COMMANDS},
		dstAccessMask       = {.MEMORY_READ, .MEMORY_WRITE},
		oldLayout           = .UNDEFINED,
		newLayout           = .GENERAL,
		srcQueueFamilyIndex = vk.QUEUE_FAMILY_IGNORED,
		dstQueueFamilyIndex = vk.QUEUE_FAMILY_IGNORED,
		image               = img.image,
		subresourceRange    = {aspectMask = img.aspect, levelCount = vk.REMAINING_MIP_LEVELS, layerCount = vk.REMAINING_ARRAY_LAYERS},
	}
	di := vk.DependencyInfo {
		sType                   = .DEPENDENCY_INFO,
		imageMemoryBarrierCount = 1,
		pImageMemoryBarriers    = &ib,
	}
	vk.CmdPipelineBarrier2(cmd, &di)
}

barrier_all :: proc(cmd: vk.CommandBuffer) {
	mb := vk.MemoryBarrier2 {
		sType         = .MEMORY_BARRIER_2,
		srcStageMask  = {.ALL_COMMANDS},
		srcAccessMask = {.MEMORY_WRITE},
		dstStageMask  = {.ALL_COMMANDS},
		dstAccessMask = {.MEMORY_READ, .MEMORY_WRITE},
	}
	di := vk.DependencyInfo {
		sType              = .DEPENDENCY_INFO,
		memoryBarrierCount = 1,
		pMemoryBarriers    = &mb,
	}
	vk.CmdPipelineBarrier2(cmd, &di)
}

record_begin :: proc(ctx: ^Vk_Ctx) -> bool {
	vk_must(vk.ResetCommandPool(ctx.device, ctx.cmd_pool, {}), "ResetCommandPool") or_return
	bi := vk.CommandBufferBeginInfo {
		sType = .COMMAND_BUFFER_BEGIN_INFO,
		flags = {.ONE_TIME_SUBMIT},
	}
	vk_must(vk.BeginCommandBuffer(ctx.cmd, &bi), "BeginCommandBuffer") or_return
	vk.CmdBindDescriptorSets(ctx.cmd, .GRAPHICS, ctx.layout, 0, 1, &ctx.set, 0, nil)
	vk.CmdBindDescriptorSets(ctx.cmd, .COMPUTE, ctx.layout, 0, 1, &ctx.set, 0, nil)
	return true
}

submit_wait :: proc(ctx: ^Vk_Ctx) -> bool {
	vk_must(vk.EndCommandBuffer(ctx.cmd), "EndCommandBuffer") or_return
	vk_must(vk.ResetFences(ctx.device, 1, &ctx.fence), "ResetFence") or_return
	si := vk.SubmitInfo {
		sType              = .SUBMIT_INFO,
		commandBufferCount = 1,
		pCommandBuffers    = &ctx.cmd,
	}
	vk_must(vk.QueueSubmit(ctx.queue, 1, &si, ctx.fence), "QueueSubmit") or_return
	vk_must(vk.WaitForFences(ctx.device, 1, &ctx.fence, true, max(u64)), "WaitForFences") or_return
	return true
}

upload_channel_img :: proc(ctx: ^Vk_Ctx, im: oksl.Channel_Image) -> (img: Vk_Img, ok: bool) {
	n_levels := 1 + len(im.levels)
	layers := max(im.layers, 1)
	img = img_create(ctx, im.width, im.height, .R8G8B8A8_UNORM, {.COLOR}, {.SAMPLED, .TRANSFER_DST}, n_levels, im.layers) or_return
	defer if !ok {
		img_destroy(ctx, &img)
	}

	total := im.width * im.height * layers * 4
	for lv in im.levels {
		total += lv.width * lv.height * layers * 4
	}
	stg := buf_create(ctx, total, true) or_return
	defer buf_destroy(ctx, &stg)
	dst := ([^]u8)(stg.cpu)

	copies := make([dynamic]vk.BufferImageCopy, context.temp_allocator)
	off := 0
	copy_level :: proc(
		dst: [^]u8,
		off: ^int,
		pixels: []u8,
		w, h, stride, lstride, layers, level: int,
		copies: ^[dynamic]vk.BufferImageCopy,
	) {
		row_bytes := w * 4
		src_pitch := stride if stride != 0 else row_bytes
		src_lpitch := lstride if lstride != 0 else src_pitch * h
		base := off^
		for layer in 0 ..< layers {
			for y in 0 ..< h {
				src_off := layer * src_lpitch + y * src_pitch
				copy(dst[off^:][:row_bytes], pixels[src_off:][:row_bytes])
				off^ += row_bytes
			}
		}
		append(copies, vk.BufferImageCopy{
			bufferOffset     = vk.DeviceSize(base),
			imageSubresource = {aspectMask = {.COLOR}, mipLevel = u32(level), layerCount = u32(layers)},
			imageExtent      = {u32(w), u32(h), 1},
		})
	}
	copy_level(dst, &off, im.pixels, im.width, im.height, im.stride, im.layer_stride, layers, 0, &copies)
	for lv, i in im.levels {
		copy_level(dst, &off, lv.texels, lv.width, lv.height, lv.stride, lv.layer_stride, layers, i + 1, &copies)
	}

	record_begin(ctx) or_return
	barrier_img_init(ctx.cmd, &img)
	vk.CmdCopyBufferToImage(ctx.cmd, stg.buf, img.image, .GENERAL, u32(len(copies)), raw_data(copies))
	barrier_all(ctx.cmd)
	submit_wait(ctx) or_return
	ok = true
	return
}

upload_img_data :: proc(ctx: ^Vk_Ctx, img: ^Vk_Img, data: []u8, mip_level := 0) -> bool {
	stg := buf_create_bytes(ctx, data) or_return
	defer buf_destroy(ctx, &stg)
	mw := max(img.w >> uint(mip_level), 1)
	mh := max(img.h >> uint(mip_level), 1)
	layers := u32(max(img.layers, 1))
	record_begin(ctx) or_return
	barrier_img_init(ctx.cmd, img)
	cp := vk.BufferImageCopy {
		imageSubresource = {aspectMask = img.aspect, mipLevel = u32(mip_level), layerCount = layers},
		imageExtent      = {u32(mw), u32(mh), 1},
	}
	vk.CmdCopyBufferToImage(ctx.cmd, stg.buf, img.image, .GENERAL, 1, &cp)
	barrier_all(ctx.cmd)
	return submit_wait(ctx)
}

readback_img :: proc(ctx: ^Vk_Ctx, img: ^Vk_Img, out: []u8, mip_level := 0) -> bool {
	stg := buf_create(ctx, len(out), true) or_return
	defer buf_destroy(ctx, &stg)
	mw := max(img.w >> uint(mip_level), 1)
	mh := max(img.h >> uint(mip_level), 1)
	layers := u32(max(img.layers, 1))
	record_begin(ctx) or_return
	barrier_all(ctx.cmd)
	cp := vk.BufferImageCopy {
		imageSubresource = {aspectMask = img.aspect, mipLevel = u32(mip_level), layerCount = layers},
		imageExtent      = {u32(mw), u32(mh), 1},
	}
	vk.CmdCopyImageToBuffer(ctx.cmd, img.image, .GENERAL, stg.buf, 1, &cp)
	barrier_all(ctx.cmd)
	submit_wait(ctx) or_return
	copy(out, ([^]u8)(stg.cpu)[:len(out)])
	return true
}

create_shader_mod :: proc(ctx: ^Vk_Ctx, words: []u32) -> (sm: vk.ShaderModule, ok: bool) {
	smci := vk.ShaderModuleCreateInfo {
		sType    = .SHADER_MODULE_CREATE_INFO,
		codeSize = len(words) * 4,
		pCode    = raw_data(words),
	}
	vk_must(vk.CreateShaderModule(ctx.device, &smci, nil, &sm), "CreateShaderModule") or_return
	return sm, true
}

create_gfx_pipe :: proc(
	ctx: ^Vk_Ctx,
	vert_spv, frag_spv: []u32,
	depth_format := vk.Format.UNDEFINED,
) -> (pipe: vk.Pipeline, ok: bool) {
	vs := create_shader_mod(ctx, vert_spv) or_return
	defer vk.DestroyShaderModule(ctx.device, vs, nil)
	fs := create_shader_mod(ctx, frag_spv) or_return
	defer vk.DestroyShaderModule(ctx.device, fs, nil)

	stages := [2]vk.PipelineShaderStageCreateInfo {
		{sType = .PIPELINE_SHADER_STAGE_CREATE_INFO, stage = {.VERTEX}, module = vs, pName = oksl.SPIRV_ENTRY},
		{sType = .PIPELINE_SHADER_STAGE_CREATE_INFO, stage = {.FRAGMENT}, module = fs, pName = oksl.SPIRV_ENTRY},
	}
	color_fmt := vk.Format.R8G8B8A8_UNORM
	blend_att := vk.PipelineColorBlendAttachmentState {
		colorWriteMask = {.R, .G, .B, .A},
	}
	vi := vk.PipelineVertexInputStateCreateInfo{sType = .PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO}
	ia := vk.PipelineInputAssemblyStateCreateInfo{sType = .PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, topology = .TRIANGLE_LIST}
	vp := vk.PipelineViewportStateCreateInfo{sType = .PIPELINE_VIEWPORT_STATE_CREATE_INFO, viewportCount = 1, scissorCount = 1}
	rs := vk.PipelineRasterizationStateCreateInfo {
		sType       = .PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		polygonMode = .FILL,
		cullMode    = {},
		frontFace   = .COUNTER_CLOCKWISE,
		lineWidth   = 1,
	}
	ms := vk.PipelineMultisampleStateCreateInfo{sType = .PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, rasterizationSamples = {._1}}
	ds := vk.PipelineDepthStencilStateCreateInfo {
		sType            = .PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		depthTestEnable  = depth_format != .UNDEFINED,
		depthWriteEnable = depth_format != .UNDEFINED,
		depthCompareOp   = .LESS,
	}
	cb := vk.PipelineColorBlendStateCreateInfo{sType = .PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, attachmentCount = 1, pAttachments = &blend_att}
	dyn := [2]vk.DynamicState{.VIEWPORT, .SCISSOR}
	ds_ci := vk.PipelineDynamicStateCreateInfo{sType = .PIPELINE_DYNAMIC_STATE_CREATE_INFO, dynamicStateCount = len(dyn), pDynamicStates = &dyn[0]}
	rend := vk.PipelineRenderingCreateInfo {
		sType                   = .PIPELINE_RENDERING_CREATE_INFO,
		colorAttachmentCount    = 1,
		pColorAttachmentFormats = &color_fmt,
		depthAttachmentFormat   = depth_format,
	}
	gpci := vk.GraphicsPipelineCreateInfo {
		sType               = .GRAPHICS_PIPELINE_CREATE_INFO,
		pNext               = &rend,
		stageCount          = len(stages),
		pStages             = &stages[0],
		pVertexInputState   = &vi,
		pInputAssemblyState = &ia,
		pViewportState      = &vp,
		pRasterizationState = &rs,
		pMultisampleState   = &ms,
		pDepthStencilState  = &ds,
		pColorBlendState    = &cb,
		pDynamicState       = &ds_ci,
		layout              = ctx.layout,
	}
	vk_must(vk.CreateGraphicsPipelines(ctx.device, 0, 1, &gpci, nil, &pipe), "CreateGraphicsPipelines") or_return
	ok = true
	return
}

create_comp_pipe :: proc(ctx: ^Vk_Ctx, comp_spv: []u32) -> (pipe: vk.Pipeline, ok: bool) {
	cs := create_shader_mod(ctx, comp_spv) or_return
	defer vk.DestroyShaderModule(ctx.device, cs, nil)
	cpci := vk.ComputePipelineCreateInfo {
		sType  = .COMPUTE_PIPELINE_CREATE_INFO,
		stage  = {sType = .PIPELINE_SHADER_STAGE_CREATE_INFO, stage = {.COMPUTE}, module = cs, pName = oksl.SPIRV_ENTRY},
		layout = ctx.layout,
	}
	vk_must(vk.CreateComputePipelines(ctx.device, 0, 1, &cpci, nil, &pipe), "CreateComputePipelines") or_return
	ok = true
	return
}

pass_begin :: proc(ctx: ^Vk_Ctx, rt: ^Vk_Img, clear_color: [4]f32, depth: ^Vk_Img = nil) {
	ca := vk.RenderingAttachmentInfo {
		sType       = .RENDERING_ATTACHMENT_INFO,
		imageView   = rt.view,
		imageLayout = .GENERAL,
		loadOp      = .CLEAR,
		storeOp     = .STORE,
		clearValue  = {color = {float32 = clear_color}},
	}
	da: vk.RenderingAttachmentInfo
	ri := vk.RenderingInfo {
		sType                = .RENDERING_INFO,
		renderArea           = {extent = {u32(rt.w), u32(rt.h)}},
		layerCount           = 1,
		colorAttachmentCount = 1,
		pColorAttachments    = &ca,
	}
	if depth != nil {
		da = {
			sType       = .RENDERING_ATTACHMENT_INFO,
			imageView   = depth.view,
			imageLayout = .GENERAL,
			loadOp      = .CLEAR,
			storeOp     = .DONT_CARE,
			clearValue  = {depthStencil = {depth = 1.0}},
		}
		ri.pDepthAttachment = &da
	}
	vk.CmdBeginRendering(ctx.cmd, &ri)
	// GPU_LAYOUT.md: flip Vulkan's clip space +Y up with a negative-height viewport.
	vp := vk.Viewport {
		x        = 0,
		y        = f32(rt.h),
		width    = f32(rt.w),
		height   = -f32(rt.h),
		minDepth = 0,
		maxDepth = 1,
	}
	vk.CmdSetViewport(ctx.cmd, 0, 1, &vp)
	sc := vk.Rect2D{extent = {u32(rt.w), u32(rt.h)}}
	vk.CmdSetScissor(ctx.cmd, 0, 1, &sc)
}

push_bytes_cmd :: proc(ctx: ^Vk_Ctx, data: []u8) {
	if len(data) > 0 {
		vk.CmdPushConstants(ctx.cmd, ctx.layout, {.VERTEX, .FRAGMENT, .COMPUTE}, 0, u32(len(data)), raw_data(data))
	}
}

// ---- Shared shader sources and structs -------------------------------------------------

Push_Draw :: struct {
	view_proj: matrix[4, 4]f32,
	tint:      [4]f32,
	count:     u32,
}

VS_SRC :: `#version 300 es
push Push_Draw {
	mat4 view_proj;
	vec4 tint;
	uint count;
} draw;
layout(location = 0) out vec4 v_color;
void main() {
	vec2 pos = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);
	gl_Position = draw.view_proj * vec4(pos, 0.0, 1.0);
	v_color = draw.tint * float(draw.count) * 0.25;
}
`

FS_SRC :: `#version 300 es
precision highp float;
push Push_Draw {
	mat4 view_proj;
	vec4 tint;
	uint count;
} draw;
layout(location = 0) in vec4 v_color;
layout(location = 0) out vec4 out_color;
void main() {
	out_color = v_color;
}
`

All_Types_Inner :: struct {
	a: [2]f32,
	b: f32,
}

All_Types_Push :: struct {
	v3:  [3]f32,
	m2:  matrix[2, 2]f32,
	iv:  [2]i32,
	uv:  [3]u32,
	v4:  [4]f32,
	m3:  matrix[3, 3]f32,
	arr: [2]All_Types_Inner,
}

ALL_TYPES_FS :: `#version 300 es
precision highp float;
struct All_Types_Inner {
	vec2 a;
	float b;
};
push All_Types_Push {
	vec3 v3;
	mat2 m2;
	ivec2 iv;
	uvec3 uv;
	vec4 v4;
	mat3 m3;
	All_Types_Inner arr[2];
} p;
layout(location = 0) out vec4 out_color;
void main() {
	int idx = int(gl_FragCoord.x) & 1;
	int band = int(gl_FragCoord.y) & 3;
	All_Types_Inner item = p.arr[idx];
	if (band == 0) {
		out_color = vec4(p.m3 * vec3(1.0, 0.0, 0.0) + vec3(item.a.x * 0.25, 0.0, 0.0), 1.0);
	} else if (band == 1) {
		out_color = vec4(p.m3 * vec3(0.0, 1.0, 0.0) + vec3(0.0, item.a.y * 0.25, 0.0), 1.0);
	} else if (band == 2) {
		out_color = vec4(p.m3 * vec3(0.0, 0.0, 1.0) + vec3(0.0, 0.0, item.b * 0.25), 1.0);
	} else {
		vec2 q = p.m2 * p.v3.xy;
		float f0 = clamp(q.x + float(p.iv.x) * 0.05 + p.v4.w * 0.2, 0.0, 1.0);
		float f1 = clamp(q.y + float(p.iv.y) * 0.05 + p.v3.z * 0.2 + float(p.uv.x) * 0.05, 0.0, 1.0);
		float f2 = clamp(p.v4.x + p.v4.y * 0.25 + float(p.uv.y + p.uv.z) * 0.04 + item.b * 0.2, 0.0, 1.0);
		out_color = vec4(f0, f1, f2, 1.0);
	}
}
`

FULLSCREEN_VS :: `#version 300 es
void main() {
	vec2 pos = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);
	gl_Position = vec4(pos, 0.0, 1.0);
}
`

Push_Discard :: struct {
	iters: i32,
	seed:  f32,
}

DISCARD_TERM_FS :: `#version 300 es
precision highp float;
push Push_Discard {
	int iters;
	float seed;
} u;
layout(location = 0) out vec4 out_color;
void maybe_discard(int i) {
	if (i == 0 && u.seed > -10.0 && gl_FragCoord.x >= 0.0) {
		discard;
	}
}
void main() {
	float acc = u.seed;
	for (int i = 0; i < u.iters; i++) {
		maybe_discard(i);
		acc = fract(acc * 1.000001 + float(i) * 1e-7 + u.seed);
	}
	out_color = vec4(acc, 1.0 - acc, 0.0, 1.0);
}
`

Vertex_R2 :: struct {
	pos: [3]f32,
	uv:  [2]f32,
}

Draw_R2 :: struct {
	view_proj: matrix[4, 4]f32,
	verts:     u64,
	tint:      [4]f32,
}

R2_VS_SRC :: `#version 300 es
struct Vertex_R2 {
	vec3 pos;
	vec2 uv;
};
push Draw_R2 {
	mat4 view_proj;
	readonly Vertex_R2* verts;
	vec4 tint;
} draw;
layout(location = 0) out vec2 v_uv;
void main() {
	Vertex_R2 v = draw.verts[gl_VertexID];
	gl_Position = draw.view_proj * vec4(v.pos, 1.0);
	v_uv = v.uv;
}
`

R2_FS_SRC :: `#version 300 es
precision highp float;
struct Vertex_R2 {
	vec3 pos;
	vec2 uv;
};
push Draw_R2 {
	mat4 view_proj;
	readonly Vertex_R2* verts;
	vec4 tint;
} draw;
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;
void main() {
	out_color = vec4(v_uv * draw.tint.xy, draw.tint.z, draw.tint.w);
}
`

// ---- Check 1: triangle + all_types -----------------------------------------------------

check_triangle :: proc(ctx: ^Vk_Ctx) -> bool {
	p, errs, ok := oksl.compile_pipeline({vertex = VS_SRC, fragment = FS_SRC}, {layout = .Oplat})
	defer oksl.destroy_pipeline(p)
	if !ok {
		fmt.eprint(oksl.format_errors(errs))
		return false
	}
	draw := Push_Draw {
		view_proj = {
			1, 0, 0, 0,
			0, 1, 0, 0,
			0, 0, 1, 0,
			0, 0, 0, 1,
		},
		tint  = {0.2, 0.4, 0.1, 0.25},
		count = 2,
	}
	push_bytes := slice.bytes_from_ptr(&draw, size_of(draw))

	W, H :: 16, 16
	rt := img_create(ctx, W, H, .R8G8B8A8_UNORM, {.COLOR}, {.COLOR_ATTACHMENT, .TRANSFER_SRC}) or_return
	defer img_destroy(ctx, &rt)
	pipe := create_gfx_pipe(ctx, p.vertex.spirv, p.fragment.spirv) or_return
	defer vk.DestroyPipeline(ctx.device, pipe, nil)

	record_begin(ctx) or_return
	barrier_img_init(ctx.cmd, &rt)
	pass_begin(ctx, &rt, {0, 0, 0, 1})
	vk.CmdBindPipeline(ctx.cmd, .GRAPHICS, pipe)
	push_bytes_cmd(ctx, push_bytes)
	vk.CmdDraw(ctx.cmd, 3, 1, 0, 0)
	vk.CmdEndRendering(ctx.cmd)
	submit_wait(ctx) or_return

	gpu_px := make([]u8, W * H * 4)
	defer delete(gpu_px)
	readback_img(ctx, &rt, gpu_px) or_return

	scratch: oksl.Scratch
	defer oksl.scratch_destroy(&scratch)
	pos := make([][4]f32, 3)
	defer delete(pos)
	varys := make([]f32, 3 * p.vertex.varying_floats)
	defer delete(varys)
	oksl.run_vertex(&p.vertex.program, push_bytes, nil, 3, pos, varys, &scratch)
	fvar := []oksl.Varying{{a = {varys[0], varys[1], varys[2], varys[3]}}}
	cpu_px := make([]u8, W * H * 4)
	defer delete(cpu_px)
	oksl.run(&p.fragment.program, push_bytes, W, H, cpu_px, W * 4, &scratch, {varyings = fvar})

	max_diff := 0
	for i in 0 ..< len(cpu_px) {
		max_diff = max(max_diff, abs(int(gpu_px[i]) - int(cpu_px[i])))
	}
	fmt.printfln("[%s] triangle parity: max_diff=%d (<=1)", ctx.device_name, max_diff)
	return max_diff <= 1
}

check_all_types :: proc(ctx: ^Vk_Ctx) -> bool {
	vm, verrs, vok := oksl.compile(FULLSCREEN_VS, {profile = .Glsl, stage = .Vertex, layout = .Oplat})
	defer oksl.destroy(vm)
	if !vok {
		fmt.eprint(oksl.format_errors(verrs))
		return false
	}
	fm, ferrs, fok := oksl.compile(ALL_TYPES_FS, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	defer oksl.destroy(fm)
	if !fok {
		fmt.eprint(oksl.format_errors(ferrs))
		return false
	}
	all_types := All_Types_Push {
		v3 = {0.35, 0.25, 0.45},
		m2 = matrix[2, 2]f32{0.8, 0.4,  0.3, 0.9},
		iv = {2, 3},
		uv = {1, 2, 3},
		v4 = {0.15, 0.35, 0.2, 0.5},
		m3 = matrix[3, 3]f32{0.12, 0.45, 0.78,  0.23, 0.56, 0.89,  0.34, 0.67, 0.91},
		arr = {{a = {0.2, 0.6}, b = 0.4}, {a = {0.7, 0.1}, b = 0.8}},
	}
	push_bytes := slice.bytes_from_ptr(&all_types, size_of(all_types))

	W, H :: 8, 8
	rt := img_create(ctx, W, H, .R8G8B8A8_UNORM, {.COLOR}, {.COLOR_ATTACHMENT, .TRANSFER_SRC}) or_return
	defer img_destroy(ctx, &rt)
	pipe := create_gfx_pipe(ctx, vm.spirv, fm.spirv) or_return
	defer vk.DestroyPipeline(ctx.device, pipe, nil)

	record_begin(ctx) or_return
	barrier_img_init(ctx.cmd, &rt)
	pass_begin(ctx, &rt, {0, 0, 0, 1})
	vk.CmdBindPipeline(ctx.cmd, .GRAPHICS, pipe)
	push_bytes_cmd(ctx, push_bytes)
	vk.CmdDraw(ctx.cmd, 3, 1, 0, 0)
	vk.CmdEndRendering(ctx.cmd)
	submit_wait(ctx) or_return

	gpu_px := make([]u8, W * H * 4)
	defer delete(gpu_px)
	readback_img(ctx, &rt, gpu_px) or_return

	scratch: oksl.Scratch
	defer oksl.scratch_destroy(&scratch)
	cpu_px := make([]u8, W * H * 4)
	defer delete(cpu_px)
	oksl.run(&fm.program, push_bytes, W, H, cpu_px, W * 4, &scratch)

	max_diff := 0
	for i in 0 ..< len(cpu_px) {
		max_diff = max(max_diff, abs(int(gpu_px[i]) - int(cpu_px[i])))
	}
	if max_diff > 1 {
		for y in 0 ..< H {
			for x in 0 ..< 2 {
				o := (y * W + x) * 4
				fmt.eprintfln("  all_types (%d,%d) gpu=%v cpu=%v", x, y, gpu_px[o:o+4], cpu_px[o:o+4])
			}
		}
	}
	fmt.printfln("[%s] all_types parity: max_diff=%d (<=1)", ctx.device_name, max_diff)
	return max_diff <= 1
}

// ---- Check 2: discard terminating ------------------------------------------------------

check_discard_terminate :: proc(ctx: ^Vk_Ctx) -> bool {
	vm, verrs, vok := oksl.compile(FULLSCREEN_VS, {profile = .Glsl, stage = .Vertex, layout = .Oplat})
	defer oksl.destroy(vm)
	if !vok {
		fmt.eprint(oksl.format_errors(verrs))
		return false
	}
	fm, ferrs, fok := oksl.compile(DISCARD_TERM_FS, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	defer oksl.destroy(fm)
	if !fok {
		fmt.eprint(oksl.format_errors(ferrs))
		return false
	}
	W, H :: 16, 16
	rt := img_create(ctx, W, H, .R8G8B8A8_UNORM, {.COLOR}, {.COLOR_ATTACHMENT, .TRANSFER_SRC}) or_return
	defer img_destroy(ctx, &rt)
	pipe := create_gfx_pipe(ctx, vm.spirv, fm.spirv) or_return
	defer vk.DestroyPipeline(ctx.device, pipe, nil)

	pd := Push_Discard{iters = 16_000_000, seed = 0.12345}
	push_bytes := slice.bytes_from_ptr(&pd, size_of(pd))

	start := time.now()
	record_begin(ctx) or_return
	barrier_img_init(ctx.cmd, &rt)
	pass_begin(ctx, &rt, {0.2, 0.4, 0.6, 1.0})
	vk.CmdBindPipeline(ctx.cmd, .GRAPHICS, pipe)
	push_bytes_cmd(ctx, push_bytes)
	vk.CmdDraw(ctx.cmd, 3, 1, 0, 0)
	vk.CmdEndRendering(ctx.cmd)
	submit_wait(ctx) or_return
	elapsed := time.since(start)

	gpu_px := make([]u8, W * H * 4)
	defer delete(gpu_px)
	readback_img(ctx, &rt, gpu_px) or_return

	want_clear := [4]u8{51, 102, 153, 255}
	for p in 0 ..< W * H {
		for c in 0 ..< 4 {
			if abs(int(gpu_px[p * 4 + c]) - int(want_clear[c])) > 2 {
				fmt.eprintfln("[%s] discard_term: pixel %d ch %d got %d want %d", ctx.device_name, p, c, gpu_px[p * 4 + c], want_clear[c])
				return false
			}
		}
	}
	ms := f64(time.duration_nanoseconds(elapsed)) / 1e6
	if elapsed > 500 * time.Millisecond {
		fmt.eprintfln("[%s] discard_term: 16M-iter loop took %.2f ms (>500 ms)", ctx.device_name, ms)
		return false
	}
	fmt.printfln("[%s] discard_term parity: %.2f ms (<500 ms), clear preserved", ctx.device_name, ms)
	return true
}

// ---- Check 3: indexed depth through a pointer ------------------------------------------

check_indexed_depth :: proc(ctx: ^Vk_Ctx) -> bool {
	p, errs, ok := oksl.compile_pipeline({vertex = R2_VS_SRC, fragment = R2_FS_SRC}, {layout = .Oplat})
	defer oksl.destroy_pipeline(p)
	if !ok {
		fmt.eprint(oksl.format_errors(errs))
		return false
	}
	verts := [8]Vertex_R2{
		{pos = {-1, -1, 0.25}, uv = {0.9, 0.2}},
		{pos = {0, -1, 0.25}, uv = {0.9, 0.2}},
		{pos = {0, 1, 0.25}, uv = {0.9, 0.2}},
		{pos = {-1, 1, 0.25}, uv = {0.9, 0.2}},
		{pos = {-1, -1, 0.75}, uv = {0.2, 0.85}},
		{pos = {1, -1, 0.75}, uv = {0.2, 0.85}},
		{pos = {1, 1, 0.75}, uv = {0.2, 0.85}},
		{pos = {-1, 1, 0.75}, uv = {0.2, 0.85}},
	}
	indices := [12]u16{4, 5, 6, 4, 6, 7, 0, 1, 2, 0, 2, 3}
	v_bytes := slice.bytes_from_ptr(&verts[0], size_of(verts))
	vb := buf_create_bytes(ctx, v_bytes) or_return
	defer buf_destroy(ctx, &vb)
	ib := buf_create_bytes(ctx, slice.bytes_from_ptr(&indices[0], size_of(indices))) or_return
	defer buf_destroy(ctx, &ib)

	W, H :: 16, 16
	rt := img_create(ctx, W, H, .R8G8B8A8_UNORM, {.COLOR}, {.COLOR_ATTACHMENT, .TRANSFER_SRC}) or_return
	defer img_destroy(ctx, &rt)
	dt := img_create(ctx, W, H, .D32_SFLOAT, {.DEPTH}, {.DEPTH_STENCIL_ATTACHMENT}) or_return
	defer img_destroy(ctx, &dt)
	pipe := create_gfx_pipe(ctx, p.vertex.spirv, p.fragment.spirv, .D32_SFLOAT) or_return
	defer vk.DestroyPipeline(ctx.device, pipe, nil)

	draw := Draw_R2 {
		view_proj = {
			1, 0, 0, 0,
			0, 1, 0, 0,
			0, 0, 1, 0,
			0, 0, 0, 1,
		},
		verts = vb.addr,
		tint  = {0.8, 0.9, 0.5, 1.0},
	}
	push_bytes := slice.bytes_from_ptr(&draw, size_of(draw))

	record_begin(ctx) or_return
	barrier_img_init(ctx.cmd, &rt)
	barrier_img_init(ctx.cmd, &dt)
	pass_begin(ctx, &rt, {0, 0, 0, 1}, &dt)
	vk.CmdBindPipeline(ctx.cmd, .GRAPHICS, pipe)
	push_bytes_cmd(ctx, push_bytes)
	vk.CmdBindIndexBuffer(ctx.cmd, ib.buf, 0, .UINT16)
	vk.CmdDrawIndexed(ctx.cmd, len(indices), 1, 0, 0, 0)
	vk.CmdEndRendering(ctx.cmd)
	submit_wait(ctx) or_return

	gpu_px := make([]u8, W * H * 4)
	defer delete(gpu_px)
	readback_img(ctx, &rt, gpu_px) or_return

	spans := []oksl.Gpu_Span{{base = vb.addr, bytes = v_bytes}}
	scratch: oksl.Scratch
	defer oksl.scratch_destroy(&scratch)
	vert_pos := make([][4]f32, len(verts))
	defer delete(vert_pos)
	vert_var := make([]f32, len(verts) * p.vertex.varying_floats)
	defer delete(vert_var)
	for vtx in 0 ..< len(verts) {
		vp: [1][4]f32
		vv := make([]f32, p.vertex.varying_floats)
		defer delete(vv)
		oksl.run_vertex(&p.vertex.program, push_bytes, nil, 1, vp[:], vv, &scratch, {first_vertex = vtx, spans = spans})
		vert_pos[vtx] = vp[0]
		copy(vert_var[vtx * p.vertex.varying_floats:], vv)
	}
	cpu_px := make([][4]f32, W * H)
	cpu_depth := make([]f32, W * H)
	defer delete(cpu_px)
	defer delete(cpu_depth)
	for &px in cpu_px {
		px = {0, 0, 0, 1}
	}
	for &d in cpu_depth {
		d = 1.0
	}
	for t := 0; t < len(indices); t += 3 {
		i0, i1, i2 := indices[t], indices[t + 1], indices[t + 2]
		z := vert_pos[i0].z
		v0 := [4]f32{vert_var[int(i0) * 2 + 0], vert_var[int(i0) * 2 + 1], 0, 0}
		xmin := min(vert_pos[i0].x, min(vert_pos[i1].x, vert_pos[i2].x))
		xmax := max(vert_pos[i0].x, max(vert_pos[i1].x, vert_pos[i2].x))
		for py in 0 ..< H {
			for px in 0 ..< W {
				ndcx := (f32(px) + 0.5) / f32(W) * 2.0 - 1.0
				if ndcx >= xmin && ndcx <= xmax && z < cpu_depth[py * W + px] {
					q_out: [4][4]f32
					q_sh: [1]oksl.Quad_Lanes
					q_orig := [1][2]i32{{i32(px), i32(py)}}
					v_rec := [8]f32{v0.x, v0.x, v0.x, v0.x, v0.y, v0.y, v0.y, v0.y}
					tgts := [1][][4]f32{q_out[:]}
					oksl.run_fragment(&p.fragment.program, push_bytes, {count = 1, origin = q_orig[:], varyings = v_rec[:]}, tgts[:], q_sh[:], &scratch, {spans = spans})
					cpu_px[py * W + px] = q_out[0]
					cpu_depth[py * W + px] = z
				}
			}
		}
	}

	max_diff := 0
	for i in 0 ..< W * H {
		for ch in 0 ..< 4 {
			cb := u8(clamp(int(cpu_px[i][ch] * 255.0 + 0.5), 0, 255))
			max_diff = max(max_diff, abs(int(gpu_px[i * 4 + ch]) - int(cb)))
		}
	}
	fmt.printfln("[%s] indexed depth parity: max_diff=%d (<=1)", ctx.device_name, max_diff)
	return max_diff <= 1
}

// ---- Check 4: fixed-rule Shadertoy draw ------------------------------------------------

check_fixed_rule :: proc(ctx: ^Vk_Ctx) -> bool {
	vs_src := `#version 300 es
layout(location = 0) out vec2 v_uv;
void main() {
	vec2 pos = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);
	v_uv = vec2(pos.x * 0.5 + 0.5, 0.5 - pos.y * 0.5);
	gl_Position = vec4(pos, 0.0, 1.0);
}
`
	fs_src := `uniform float uScale;
uniform vec2 uShift;
void mainImage(out vec4 c, in vec2 p) {
	vec2 uv = (p + uShift) / iResolution.xy;
	c = vec4(uv.x * uScale, uv.y, iTime * 0.25, 1.0);
}
`
	vm, verrs, vok := oksl.compile(vs_src, {profile = .Glsl, stage = .Vertex, layout = .Oplat})
	defer oksl.destroy(vm)
	if !vok {
		fmt.eprint(oksl.format_errors(verrs))
		return false
	}
	fm, ferrs, fok := oksl.compile(fs_src, {profile = .Shadertoy, stage = .Fragment, layout = .Oplat})
	defer oksl.destroy(fm)
	if !fok {
		fmt.eprint(oksl.format_errors(ferrs))
		return false
	}

	W, H :: 16, 16
	rec_words := make([]u32, (fm.block_size + 3) / 4)
	defer delete(rec_words)
	rec := slice.to_bytes(rec_words)[:fm.block_size]
	oksl.write_builtins(fm, rec, {resolution = {W, H, 1}, time = 2.0})
	oksl.set_uniform(fm, rec, "uScale", {0.75})
	oksl.set_uniform(fm, rec, "uShift", {1.5, 2.5})

	ub := buf_create_bytes(ctx, rec) or_return
	defer buf_destroy(ctx, &ub)
	st_push := [5]u64{ub.addr, 0, 0, 0, 0}
	push_bytes := slice.bytes_from_ptr(&st_push[0], fm.push.size)

	rt := img_create(ctx, W, H, .R8G8B8A8_UNORM, {.COLOR}, {.COLOR_ATTACHMENT, .TRANSFER_SRC}) or_return
	defer img_destroy(ctx, &rt)
	pipe := create_gfx_pipe(ctx, vm.spirv, fm.spirv) or_return
	defer vk.DestroyPipeline(ctx.device, pipe, nil)

	record_begin(ctx) or_return
	barrier_img_init(ctx.cmd, &rt)
	pass_begin(ctx, &rt, {0, 0, 0, 1})
	vk.CmdBindPipeline(ctx.cmd, .GRAPHICS, pipe)
	push_bytes_cmd(ctx, push_bytes)
	vk.CmdDraw(ctx.cmd, 3, 1, 0, 0)
	vk.CmdEndRendering(ctx.cmd)
	submit_wait(ctx) or_return

	gpu_px := make([]u8, W * H * 4)
	defer delete(gpu_px)
	readback_img(ctx, &rt, gpu_px) or_return

	scratch: oksl.Scratch
	defer oksl.scratch_destroy(&scratch)
	cpu_px := make([]u8, W * H * 4)
	defer delete(cpu_px)
	oksl.run(&fm.program, push_bytes, W, H, cpu_px, W * 4, &scratch, {spans = {{base = ub.addr, bytes = rec}}})

	max_diff := 0
	for i in 0 ..< len(cpu_px) {
		max_diff = max(max_diff, abs(int(gpu_px[i]) - int(cpu_px[i])))
	}
	fmt.printfln("[%s] fixed_rule parity: max_diff=%d (<=1)", ctx.device_name, max_diff)
	return max_diff <= 1
}

check_fixed_rule_bool_and_matrices :: proc(ctx: ^Vk_Ctx) -> bool {
	vs_src := `#version 300 es
layout(location = 0) out vec2 v_uv;
void main() {
	vec2 pos = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);
	v_uv = vec2(pos.x * 0.5 + 0.5, 0.5 - pos.y * 0.5);
	gl_Position = vec4(pos, 0.0, 1.0);
}`
	fs_src := `#version 300 es
precision highp float;
uniform bool u_flag;
uniform bvec3 u_mask;
uniform bool u_flags[2];
uniform mat2 u_m2;
uniform mat3 u_m3;
uniform mat4 u_m4;
uniform mat2 u_m2_arr[2];
uniform mat3 u_m3_arr[2];
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 fragColor;
void main() {
	vec2 a = (u_m2 * u_m2_arr[u_flags[0] ? 0 : 1]) * v_uv;
	vec3 b = (u_m3 * u_m3_arr[u_flags[1] ? 1 : 0]) * vec3(v_uv, 1.0);
	vec4 c = u_m4 * vec4(a, b.x, 1.0);
	vec3 rgb = clamp(vec3(
		u_mask.x ? c.x : b.x,
		u_mask.y ? c.y : b.y,
		(u_flag && u_mask.z) ? c.z : b.z,
	), 0.0, 1.0);
	fragColor = vec4(rgb, 1.0);
}`
	vm, verrs, vok := oksl.compile(vs_src, {profile = .Glsl, stage = .Vertex, layout = .Oplat})
	defer oksl.destroy(vm)
	if !vok {
		fmt.eprint(oksl.format_errors(verrs))
		return false
	}
	fm, ferrs, fok := oksl.compile(fs_src, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	defer oksl.destroy(fm)
	if !fok {
		fmt.eprint(oksl.format_errors(ferrs))
		return false
	}
	W, H :: 16, 16
	rec_words := make([]u32, (fm.block_size + 3) / 4)
	defer delete(rec_words)
	rec := slice.to_bytes(rec_words)[:fm.block_size]
	m2 := [4]f32{0.8, 0.15, -0.2, 0.9}
	m2_1 := [4]f32{0.6, 0.25, 0.1, 0.7}
	m3 := [9]f32{0.6, 0.1, 0.0,  -0.1, 0.7, 0.1,  0.15, 0.05, 0.8}
	m3_1 := [9]f32{0.5, 0.2, 0.0,  0.0, 0.8, 0.1,  0.2, 0.1, 0.6}
	m4 := [16]f32{0.9, 0.1, 0.0, 0.0,  0.0, 0.8, 0.1, 0.0,  0.1, 0.0, 0.7, 0.0,  0.15, 0.2, 0.25, 1.0}
	rt := img_create(ctx, W, H, .R8G8B8A8_UNORM, {.COLOR}, {.COLOR_ATTACHMENT, .TRANSFER_SRC}) or_return
	defer img_destroy(ctx, &rt)
	pipe := create_gfx_pipe(ctx, vm.spirv, fm.spirv) or_return
	defer vk.DestroyPipeline(ctx.device, pipe, nil)

	worst := 0
	for flag in 0 ..< 2 {
		for &b in rec { b = 0 }
		oksl.set_uniform(fm, rec, "u_flag", {f32(flag)})
		if flag == 0 {
			oksl.set_uniform(fm, rec, "u_mask", {1, 0, 1})
		} else {
			oksl.set_uniform(fm, rec, "u_mask", {0, 1, 1})
			if uf, ok := oksl.find_uniform(fm, "u_flag"); ok {
				(^u32)(&rec[uf.offset])^ = 7
			}
		}
		oksl.set_uniform(fm, rec, "u_flags", {f32(flag)}, 0)
		oksl.set_uniform(fm, rec, "u_flags", {f32(flag)}, 1)
		oksl.set_uniform(fm, rec, "u_m2", m2[:])
		oksl.set_uniform(fm, rec, "u_m3", m3[:])
		oksl.set_uniform(fm, rec, "u_m4", m4[:])
		oksl.set_uniform(fm, rec, "u_m2_arr", m2[:], 0)
		oksl.set_uniform(fm, rec, "u_m2_arr", m2_1[:], 1)
		oksl.set_uniform(fm, rec, "u_m3_arr", m3[:], 0)
		oksl.set_uniform(fm, rec, "u_m3_arr", m3_1[:], 1)

		ub := buf_create_bytes(ctx, rec) or_return
		defer buf_destroy(ctx, &ub)
		push_bytes := slice.bytes_from_ptr(&ub.addr, size_of(u64))

		record_begin(ctx) or_return
		barrier_img_init(ctx.cmd, &rt)
		pass_begin(ctx, &rt, {0, 0, 0, 1})
		vk.CmdBindPipeline(ctx.cmd, .GRAPHICS, pipe)
		push_bytes_cmd(ctx, push_bytes)
		vk.CmdDraw(ctx.cmd, 3, 1, 0, 0)
		vk.CmdEndRendering(ctx.cmd)
		submit_wait(ctx) or_return

		gpu_px := make([]u8, W * H * 4)
		defer delete(gpu_px)
		readback_img(ctx, &rt, gpu_px) or_return

		scratch: oksl.Scratch
		defer oksl.scratch_destroy(&scratch)
		cpu_px := make([]u8, W * H * 4)
		defer delete(cpu_px)
		oksl.run(&fm.program, push_bytes, W, H, cpu_px, W * 4, &scratch, {spans = {{base = ub.addr, bytes = rec}}})

		for i in 0 ..< len(cpu_px) {
			worst = max(worst, abs(int(gpu_px[i]) - int(cpu_px[i])))
		}
	}
	fmt.printfln("[%s] fixed_rule_bool_matrices parity: worst max_diff=%d (<=1)", ctx.device_name, worst)
	return worst <= 1
}

// ---- Check 5: textured quad (all 8 samplers), 2D array, Shadertoy channel ------------

check_textured_quad :: proc(ctx: ^Vk_Ctx) -> bool {
	vs_src := `#version 300 es
struct Vertex { vec3 pos; vec2 uv; };
push Quad {
	readonly Vertex* verts;
	texture2D tex;
	sampler smp_a;
	sampler smp_b;
	float lod;
} d;
layout(location = 0) out vec2 v_uv;
void main() {
	Vertex v = d.verts[gl_VertexID];
	gl_Position = vec4(v.pos, 1.0);
	v_uv = v.uv;
}`
	fs_src := `#version 300 es
precision highp float;
struct Vertex { vec3 pos; vec2 uv; };
push Quad {
	readonly Vertex* verts;
	texture2D tex;
	sampler smp_a;
	sampler smp_b;
	float lod;
} d;
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 fragColor;
vec4 helper(texture2D t, sampler s, vec2 uv, float lod) {
	return textureLod(t, s, uv, lod);
}
void main() {
	vec4 a = texture(d.tex, d.smp_a, v_uv);
	vec4 b = helper(d.tex, d.smp_b, v_uv * 1.5, d.lod);
	fragColor = 0.5 * (a + b);
}`
	pipe_m, errs, ok := oksl.compile_pipeline({vertex = vs_src, fragment = fs_src}, {layout = .Oplat})
	defer oksl.destroy_pipeline(pipe_m)
	if !ok {
		fmt.eprint(oksl.format_errors(errs))
		return false
	}

	TW, TH :: 16, 16
	src_px := make([]u8, TW * TH * 4)
	defer delete(src_px)
	for y in 0 ..< TH {
		for x in 0 ..< TW {
			i := (y * TW + x) * 4
			src_px[i + 0] = u8((x * 17 + y * 5) & 0xFF)
			src_px[i + 1] = u8((y * 19 + 40) & 0xFF)
			src_px[i + 2] = u8(((TW - x) * 13 + y * 7) & 0xFF)
			src_px[i + 3] = 255
		}
	}
	n_levels := oksl.channel_level_count(TW, TH)
	backing := make([]u8, oksl.channel_levels_bytes(.Rgba8, 4, TW, TH, n_levels, 1))
	defer delete(backing)
	levels: [oksl.CHANNEL_MAX_LEVELS]oksl.Channel_Level
	oksl.channel_levels_layout(levels[:n_levels - 1], backing, .Rgba8, 4, TW, TH, 1)
	img := oksl.Channel_Image{format = .Rgba8, pixels = src_px, width = TW, height = TH, stride = TW * 4, levels = levels[:n_levels - 1]}
	oksl.channel_build_levels(img)

	vtex := upload_channel_img(ctx, img) or_return
	defer img_destroy(ctx, &vtex)
	TEX_SLOT :: 3
	set_sampled_slot(ctx, TEX_SLOT, &vtex)
	defer clear_sampled_slot(ctx, TEX_SLOT)

	verts := [6]Vertex_R2{
		{pos = {-1, 1, 0}, uv = {0, 0}},
		{pos = {1, 1, 0}, uv = {1, 0}},
		{pos = {-1, -1, 0}, uv = {0, 1}},
		{pos = {1, 1, 0}, uv = {1, 0}},
		{pos = {1, -1, 0}, uv = {1, 1}},
		{pos = {-1, -1, 0}, uv = {0, 1}},
	}
	v_bytes := slice.bytes_from_ptr(&verts[0], size_of(verts))
	vb := buf_create_bytes(ctx, v_bytes) or_return
	defer buf_destroy(ctx, &vb)

	W, H :: 16, 16
	rt := img_create(ctx, W, H, .R8G8B8A8_UNORM, {.COLOR}, {.COLOR_ATTACHMENT, .TRANSFER_SRC}) or_return
	defer img_destroy(ctx, &rt)
	gpipe := create_gfx_pipe(ctx, pipe_m.vertex.spirv, pipe_m.fragment.spirv) or_return
	defer vk.DestroyPipeline(ctx.device, gpipe, nil)

	Quad_Push :: struct {
		verts: u64,
		tex:   u32,
		smp_a: u32,
		smp_b: u32,
		lod:   f32,
	}
	gpu_px := make([]u8, W * H * 4)
	cpu_px := make([]u8, W * H * 4)
	defer delete(gpu_px)
	defer delete(cpu_px)
	scratch: oksl.Scratch
	defer oksl.scratch_destroy(&scratch)

	// Exercise all 8 fixed OPLAT_SAMPLERS across binding 2.
	worst := 0
	for s_idx in 0 ..< len(oksl.OPLAT_SAMPLERS) {
		sb_idx := (s_idx + 3) & 7
		qp := Quad_Push {
			verts = vb.addr,
			tex   = 0x1234_0000 | TEX_SLOT,
			smp_a = 0xBEEF_0000 | u32(s_idx),
			smp_b = 0xCAFE_0000 | u32(sb_idx),
			lod   = 0.75,
		}
		push_bytes := slice.bytes_from_ptr(&qp, size_of(qp))

		record_begin(ctx) or_return
		barrier_img_init(ctx.cmd, &rt)
		pass_begin(ctx, &rt, {0, 0, 0, 1})
		vk.CmdBindPipeline(ctx.cmd, .GRAPHICS, gpipe)
		push_bytes_cmd(ctx, push_bytes)
		vk.CmdDraw(ctx.cmd, 6, 1, 0, 0)
		vk.CmdEndRendering(ctx.cmd)
		submit_wait(ctx) or_return
		readback_img(ctx, &rt, gpu_px) or_return

		textures := [4]oksl.Channel_Image{}
		textures[TEX_SLOT] = img
		oksl.run(&pipe_m.fragment.program, push_bytes, W, H, cpu_px, W * 4, &scratch, {
			spans    = {{base = vb.addr, bytes = v_bytes}},
			textures = textures[:],
			samplers = oksl.OPLAT_SAMPLERS[:],
		})
		max_diff := 0
		for i in 0 ..< len(cpu_px) {
			max_diff = max(max_diff, abs(int(gpu_px[i]) - int(cpu_px[i])))
		}
		worst = max(worst, max_diff)
		if max_diff > 2 {
			fmt.eprintfln("[%s] textured_quad sampler %d: max_diff=%d (>2)", ctx.device_name, s_idx, max_diff)
			return false
		}
	}
	fmt.printfln("[%s] textured_quad parity (all 8 samplers): worst max_diff=%d (<=2)", ctx.device_name, worst)
	return true
}

check_texture_array :: proc(ctx: ^Vk_Ctx) -> bool {
	vs_src := `#version 300 es
layout(location = 0) out vec2 v_uv;
void main() {
	vec2 pos = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);
	v_uv = vec2(pos.x * 0.5 + 0.5, 0.5 - pos.y * 0.5);
	gl_Position = vec4(pos, 0.0, 1.0);
}`
	fs_src := `#version 300 es
precision highp float;
push TexArr {
	texture2DArray arr;
	sampler smp;
	float layer;
} d;
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 fragColor;
void main() {
	ivec3 sz = textureSize(d.arr, 0);
	vec4 s = texture(d.arr, d.smp, vec3(v_uv, d.layer));
	vec4 f = texelFetch(d.arr, ivec3(1, 2, int(d.layer)), 0);
	fragColor = vec4(0.5 * (s.rgb + f.rgb), float(sz.z) * 0.25);
}`
	vm, verrs, vok := oksl.compile(vs_src, {profile = .Glsl, stage = .Vertex, layout = .Oplat})
	defer oksl.destroy(vm)
	if !vok {
		fmt.eprint(oksl.format_errors(verrs))
		return false
	}
	fm, ferrs, fok := oksl.compile(fs_src, {profile = .Glsl, stage = .Fragment, layout = .Oplat})
	defer oksl.destroy(fm)
	if !fok {
		fmt.eprint(oksl.format_errors(ferrs))
		return false
	}

	AW, AH, ALAYERS :: 8, 8, 2
	arr_px := make([]u8, AW * AH * ALAYERS * 4)
	defer delete(arr_px)
	for layer in 0 ..< ALAYERS {
		for y in 0 ..< AH {
			for x in 0 ..< AW {
				i := ((layer * AH + y) * AW + x) * 4
				arr_px[i + 0] = u8(20 + x * 25 if layer == 0 else 220 - x * 20)
				arr_px[i + 1] = u8(220 - y * 20 if layer == 0 else 30 + y * 25)
				arr_px[i + 2] = u8(40 + layer * 140)
				arr_px[i + 3] = 255
			}
		}
	}
	n_levels := oksl.channel_level_count(AW, AH)
	backing := make([]u8, oksl.channel_levels_bytes(.Rgba8, 4, AW, AH, n_levels, ALAYERS))
	defer delete(backing)
	levels: [oksl.CHANNEL_MAX_LEVELS]oksl.Channel_Level
	oksl.channel_levels_layout(levels[:n_levels - 1], backing, .Rgba8, 4, AW, AH, ALAYERS)
	img := oksl.Channel_Image{format = .Rgba8, pixels = arr_px, width = AW, height = AH, layers = ALAYERS, stride = AW * 4, levels = levels[:n_levels - 1]}
	oksl.channel_build_levels(img)

	vtex := upload_channel_img(ctx, img) or_return
	defer img_destroy(ctx, &vtex)
	ARR_SLOT :: 1
	set_sampled_slot(ctx, ARR_SLOT, &vtex)
	defer clear_sampled_slot(ctx, ARR_SLOT)

	Push :: struct { arr, smp: u32, layer: f32 }
	p := Push{arr = 0x0003_0000 | ARR_SLOT, smp = 0x0007_0000, layer = 1.0}
	push_bytes := slice.bytes_from_ptr(&p, size_of(p))

	W, H :: 16, 16
	rt := img_create(ctx, W, H, .R8G8B8A8_UNORM, {.COLOR}, {.COLOR_ATTACHMENT, .TRANSFER_SRC}) or_return
	defer img_destroy(ctx, &rt)
	pipe := create_gfx_pipe(ctx, vm.spirv, fm.spirv) or_return
	defer vk.DestroyPipeline(ctx.device, pipe, nil)

	record_begin(ctx) or_return
	barrier_img_init(ctx.cmd, &rt)
	pass_begin(ctx, &rt, {0, 0, 0, 1})
	vk.CmdBindPipeline(ctx.cmd, .GRAPHICS, pipe)
	push_bytes_cmd(ctx, push_bytes)
	vk.CmdDraw(ctx.cmd, 3, 1, 0, 0)
	vk.CmdEndRendering(ctx.cmd)
	submit_wait(ctx) or_return

	gpu_px := make([]u8, W * H * 4)
	defer delete(gpu_px)
	readback_img(ctx, &rt, gpu_px) or_return

	textures := [2]oksl.Channel_Image{}
	textures[ARR_SLOT] = img
	scratch: oksl.Scratch
	defer oksl.scratch_destroy(&scratch)
	cpu_px := make([]u8, W * H * 4)
	defer delete(cpu_px)
	oksl.run(&fm.program, push_bytes, W, H, cpu_px, W * 4, &scratch, {textures = textures[:], samplers = oksl.OPLAT_SAMPLERS[:]})

	max_diff := 0
	for i in 0 ..< len(cpu_px) {
		max_diff = max(max_diff, abs(int(gpu_px[i]) - int(cpu_px[i])))
	}
	fmt.printfln("[%s] texture_array parity: max_diff=%d (<=2)", ctx.device_name, max_diff)
	return max_diff <= 2
}

check_shadertoy_tex :: proc(ctx: ^Vk_Ctx) -> bool {
	vs_src := `#version 300 es
layout(location = 0) out vec2 v_uv;
void main() {
	vec2 pos = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);
	v_uv = vec2(pos.x * 0.5 + 0.5, 0.5 - pos.y * 0.5);
	gl_Position = vec4(pos, 0.0, 1.0);
}`
	fs_src := `uniform float uGain;
void mainImage(out vec4 fragColor, in vec2 fragCoord) {
	vec2 uv = fragCoord / iResolution.xy;
	fragColor = texture(iChannel0, uv) * uGain;
}`
	vm, verrs, vok := oksl.compile(vs_src, {profile = .Glsl, stage = .Vertex, layout = .Oplat})
	defer oksl.destroy(vm)
	if !vok {
		fmt.eprint(oksl.format_errors(verrs))
		return false
	}
	fm, ferrs, fok := oksl.compile(fs_src, {profile = .Shadertoy, stage = .Fragment, layout = .Oplat})
	defer oksl.destroy(fm)
	if !fok {
		fmt.eprint(oksl.format_errors(ferrs))
		return false
	}

	TW, TH :: 8, 8
	src_px := make([]u8, TW * TH * 4)
	defer delete(src_px)
	for y in 0 ..< TH {
		for x in 0 ..< TW {
			i := (y * TW + x) * 4
			src_px[i + 0] = u8(30 + x * 28)
			src_px[i + 1] = u8(240 - y * 24)
			src_px[i + 2] = u8((x ~ y) * 32)
			src_px[i + 3] = 255
		}
	}
	n_levels := oksl.channel_level_count(TW, TH)
	backing := make([]u8, oksl.channel_levels_bytes(.Rgba8, 4, TW, TH, n_levels, 1))
	defer delete(backing)
	levels: [oksl.CHANNEL_MAX_LEVELS]oksl.Channel_Level
	oksl.channel_levels_layout(levels[:n_levels - 1], backing, .Rgba8, 4, TW, TH, 1)
	img := oksl.Channel_Image{format = .Rgba8, pixels = src_px, width = TW, height = TH, stride = TW * 4, levels = levels[:n_levels - 1]}
	oksl.channel_build_levels(img)

	vtex := upload_channel_img(ctx, img) or_return
	defer img_destroy(ctx, &vtex)
	SLOT :: 2
	set_sampled_slot(ctx, SLOT, &vtex)
	defer clear_sampled_slot(ctx, SLOT)

	W, H :: 16, 16
	rec_words := make([]u32, (fm.block_size + 3) / 4)
	defer delete(rec_words)
	rec := slice.to_bytes(rec_words)[:fm.block_size]
	oksl.write_builtins(fm, rec, {resolution = {W, H, 1}, channel_resolution = {{TW, TH, 1}, {}, {}, {}}})
	oksl.set_uniform(fm, rec, "uGain", {0.9})
	ub := buf_create_bytes(ctx, rec) or_return
	defer buf_destroy(ctx, &ub)

	St_Push :: struct { u: u64, t0, s0, t1, s1, t2, s2, t3, s3: u32 }
	stp := St_Push{u = ub.addr, t0 = 0x0009_0000 | SLOT, s0 = 0x000A_0000}
	push_bytes := slice.bytes_from_ptr(&stp, size_of(stp))

	rt := img_create(ctx, W, H, .R8G8B8A8_UNORM, {.COLOR}, {.COLOR_ATTACHMENT, .TRANSFER_SRC}) or_return
	defer img_destroy(ctx, &rt)
	pipe := create_gfx_pipe(ctx, vm.spirv, fm.spirv) or_return
	defer vk.DestroyPipeline(ctx.device, pipe, nil)

	record_begin(ctx) or_return
	barrier_img_init(ctx.cmd, &rt)
	pass_begin(ctx, &rt, {0, 0, 0, 1})
	vk.CmdBindPipeline(ctx.cmd, .GRAPHICS, pipe)
	push_bytes_cmd(ctx, push_bytes)
	vk.CmdDraw(ctx.cmd, 3, 1, 0, 0)
	vk.CmdEndRendering(ctx.cmd)
	submit_wait(ctx) or_return

	gpu_px := make([]u8, W * H * 4)
	defer delete(gpu_px)
	readback_img(ctx, &rt, gpu_px) or_return

	textures := [3]oksl.Channel_Image{}
	textures[SLOT] = img
	scratch: oksl.Scratch
	defer oksl.scratch_destroy(&scratch)
	cpu_px := make([]u8, W * H * 4)
	defer delete(cpu_px)
	oksl.run(&fm.program, push_bytes, W, H, cpu_px, W * 4, &scratch, {spans = {{base = ub.addr, bytes = rec}}, textures = textures[:], samplers = oksl.OPLAT_SAMPLERS[:]})

	max_diff := 0
	for i in 0 ..< len(cpu_px) {
		max_diff = max(max_diff, abs(int(gpu_px[i]) - int(cpu_px[i])))
	}
	fmt.printfln("[%s] shadertoy_tex parity: max_diff=%d (<=2)", ctx.device_name, max_diff)
	return max_diff <= 2
}

check_fixed_rule_textured :: proc(ctx: ^Vk_Ctx, label, fs_src: string, profile: oksl.Profile, is_sksl: bool) -> bool {
	vs_src := `#version 300 es
layout(location = 0) out vec2 v_uv;
void main() {
	vec2 pos = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);
	v_uv = vec2(pos.x * 0.5 + 0.5, 0.5 - pos.y * 0.5);
	gl_Position = vec4(pos, 0.0, 1.0);
}`
	vm, verrs, vok := oksl.compile(vs_src, {profile = .Glsl, stage = .Vertex, layout = .Oplat})
	defer oksl.destroy(vm)
	if !vok {
		fmt.eprint(oksl.format_errors(verrs))
		return false
	}
	fm, ferrs, fok := oksl.compile(fs_src, {profile = profile, stage = .Fragment, layout = .Oplat})
	defer oksl.destroy(fm)
	if !fok {
		fmt.eprint(oksl.format_errors(ferrs))
		return false
	}

	TW, TH :: 8, 8
	src_px := make([]u8, TW * TH * 4)
	defer delete(src_px)
	for y in 0 ..< TH {
		for x in 0 ..< TW {
			i := (y * TW + x) * 4
			src_px[i + 0] = u8(25 + x * 29)
			src_px[i + 1] = u8(230 - y * 22)
			src_px[i + 2] = u8(((x * 3 + y * 5) & 7) * 32)
			src_px[i + 3] = 255
		}
	}
	n_levels := oksl.channel_level_count(TW, TH)
	backing := make([]u8, oksl.channel_levels_bytes(.Rgba8, 4, TW, TH, n_levels, 1))
	defer delete(backing)
	levels: [oksl.CHANNEL_MAX_LEVELS]oksl.Channel_Level
	oksl.channel_levels_layout(levels[:n_levels - 1], backing, .Rgba8, 4, TW, TH, 1)
	img := oksl.Channel_Image{format = .Rgba8, pixels = src_px, width = TW, height = TH, stride = TW * 4, levels = levels[:n_levels - 1]}
	oksl.channel_build_levels(img)

	vtex := upload_channel_img(ctx, img) or_return
	defer img_destroy(ctx, &vtex)
	SLOT :: 1
	set_sampled_slot(ctx, SLOT, &vtex)
	defer clear_sampled_slot(ctx, SLOT)

	W, H :: 16, 16
	rec_words := make([]u32, (fm.block_size + 3) / 4)
	defer delete(rec_words)
	rec := slice.to_bytes(rec_words)[:fm.block_size]
	if is_sksl {
		oksl.write_builtins(fm, rec, {resolution = {W, H, 1}, channel_resolution = {{TW, TH, 1}, {}, {}, {}}})
		oksl.set_uniform(fm, rec, "uMix", {0.75})
		oksl.set_uniform(fm, rec, "uTint", {0.9, 0.7, 1.0, 1.0})
	} else {
		oksl.set_uniform(fm, rec, "uTint", {0.85, 0.95, 0.75, 1.0})
		oksl.set_uniform(fm, rec, "uBias", {0.12})
	}
	ub := buf_create_bytes(ctx, rec) or_return
	defer buf_destroy(ctx, &ub)

	Push_Pair :: struct { u: u64, tex, smp: u32 }
	#assert(size_of(Push_Pair) == 16)
	pp := Push_Pair{u = ub.addr, tex = 0x0001_0000 | SLOT, smp = 0x0002_0000}
	push_bytes := slice.bytes_from_ptr(&pp, size_of(pp))

	rt := img_create(ctx, W, H, .R8G8B8A8_UNORM, {.COLOR}, {.COLOR_ATTACHMENT, .TRANSFER_SRC}) or_return
	defer img_destroy(ctx, &rt)
	pipe := create_gfx_pipe(ctx, vm.spirv, fm.spirv) or_return
	defer vk.DestroyPipeline(ctx.device, pipe, nil)

	record_begin(ctx) or_return
	barrier_img_init(ctx.cmd, &rt)
	pass_begin(ctx, &rt, {0, 0, 0, 1})
	vk.CmdBindPipeline(ctx.cmd, .GRAPHICS, pipe)
	push_bytes_cmd(ctx, push_bytes)
	vk.CmdDraw(ctx.cmd, 3, 1, 0, 0)
	vk.CmdEndRendering(ctx.cmd)
	submit_wait(ctx) or_return

	gpu_px := make([]u8, W * H * 4)
	defer delete(gpu_px)
	readback_img(ctx, &rt, gpu_px) or_return

	textures := [2]oksl.Channel_Image{}
	textures[SLOT] = img
	scratch: oksl.Scratch
	defer oksl.scratch_destroy(&scratch)
	cpu_px := make([]u8, W * H * 4)
	defer delete(cpu_px)
	oksl.run(&fm.program, push_bytes, W, H, cpu_px, W * 4, &scratch, {spans = {{base = ub.addr, bytes = rec}}, textures = textures[:], samplers = oksl.OPLAT_SAMPLERS[:]})

	max_diff := 0
	for i in 0 ..< len(cpu_px) {
		max_diff = max(max_diff, abs(int(gpu_px[i]) - int(cpu_px[i])))
	}
	fmt.printfln("[%s] %s parity: max_diff=%d (<=2)", ctx.device_name, label, max_diff)
	return max_diff <= 2
}

check_fixed_rule_glsl :: proc(ctx: ^Vk_Ctx) -> bool {
	return check_fixed_rule_textured(ctx, "fixed_rule_glsl", `#version 300 es
precision highp float;
uniform vec4 uTint;
uniform float uBias;
uniform sampler2D uTex;
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 fragColor;
void main() {
	fragColor = texture(uTex, v_uv) * uTint + vec4(uBias, uBias * 0.5, 0.0, 0.0);
}`, .Glsl, false)
}

check_fixed_rule_sksl :: proc(ctx: ^Vk_Ctx) -> bool {
	return check_fixed_rule_textured(ctx, "fixed_rule_sksl", `uniform shader child;
uniform float uMix;
uniform float4 uTint;
half4 main(float2 coord) {
	half4 s = child.eval(coord * float2(0.5, 0.5));
	return mix(uTint, s, uMix);
}`, .Sksl, true)
}

// ---- Check 6 & 7: Compute storage images + atomic histogram + nv12.comp -----------------

check_compute_storage_and_hist :: proc(ctx: ^Vk_Ctx) -> bool {
	comp_src := `#version 310 es
layout(local_size_x = 8, local_size_y = 8) in;
push Compute_R4_Push {
	layout(rgba8) writeonly image2D out_rgba8;
	layout(rgba8) image2D accum_rgba8;
	uint* hist;
	uvec2 size;
} c;
void main() {
	uvec2 q = gl_GlobalInvocationID.xy;
	if (q.x >= c.size.x || q.y >= c.size.y) {
		return;
	}
	ivec2 p = ivec2(q);
	vec4 prev = imageLoad(c.accum_rgba8, p);
	float delta = float((q.x + q.y * 2u) & 7u) / 32.0;
	vec4 next = clamp(prev + vec4(delta, 0.125, 0.25, 0.0), vec4(0.0), vec4(1.0));
	imageStore(c.accum_rgba8, p, next);
	vec4 rgba = vec4(float(q.x) / float(c.size.x), float(q.y) / float(c.size.y), next.x, 1.0);
	imageStore(c.out_rgba8, p, rgba);
	uint bin = (q.x * 3u + q.y * 5u) & 7u;
	atomicAdd(c.hist[bin], 1u);
}`
	Compute_R4_Push :: struct {
		out_rgba8:   u32,
		accum_rgba8: u32,
		hist:        u64,
		size:        [2]u32,
	}
	m, errs, ok := oksl.compile(comp_src, {profile = .Glsl, stage = .Compute, layout = .Oplat})
	defer oksl.destroy(m)
	if !ok {
		fmt.eprint(oksl.format_errors(errs))
		return false
	}
	pipe := create_comp_pipe(ctx, m.spirv) or_return
	defer vk.DestroyPipeline(ctx.device, pipe, nil)

	W, H :: 16, 16
	img_out := img_create(ctx, W, H, .R8G8B8A8_UNORM, {.COLOR}, {.STORAGE, .TRANSFER_SRC}) or_return
	defer img_destroy(ctx, &img_out)
	img_rw := img_create(ctx, W, H, .R8G8B8A8_UNORM, {.COLOR}, {.STORAGE, .TRANSFER_SRC, .TRANSFER_DST}) or_return
	defer img_destroy(ctx, &img_rw)

	rw_init := make([]u8, W * H * 4)
	defer delete(rw_init)
	for y in 0 ..< H {
		for x in 0 ..< W {
			i := (y * W + x) * 4
			rw_init[i + 0] = u8((x * 7 + y * 13 + 17) & 0x7F)
			rw_init[i + 1] = u8((x * 11 + y * 5 + 3) & 0x7F)
			rw_init[i + 2] = 30
			rw_init[i + 3] = 255
		}
	}
	upload_img_data(ctx, &img_rw, rw_init) or_return

	set_storage_slot(ctx, 0, &img_out)
	set_storage_slot(ctx, 1, &img_rw)

	hist_init: [8]u32
	hb := buf_create_bytes(ctx, slice.to_bytes(hist_init[:])) or_return
	defer buf_destroy(ctx, &hb)

	push := Compute_R4_Push{
		out_rgba8   = 0x0001_0000,
		accum_rgba8 = 0x0002_0001,
		hist        = hb.addr,
		size        = {W, H},
	}
	push_bytes := slice.bytes_from_ptr(&push, size_of(push))

	record_begin(ctx) or_return
	barrier_img_init(ctx.cmd, &img_out)
	vk.CmdBindPipeline(ctx.cmd, .COMPUTE, pipe)
	push_bytes_cmd(ctx, push_bytes)
	vk.CmdDispatch(ctx.cmd, 2, 2, 1)
	barrier_all(ctx.cmd)
	submit_wait(ctx) or_return

	gpu_out := make([]u8, W * H * 4)
	defer delete(gpu_out)
	readback_img(ctx, &img_out, gpu_out) or_return
	gpu_rw := make([]u8, W * H * 4)
	defer delete(gpu_rw)
	readback_img(ctx, &img_rw, gpu_rw) or_return
	gpu_hist := ([^]u32)(hb.cpu)[:8]

	cpu_out := make([]u8, W * H * 4)
	defer delete(cpu_out)
	cpu_rw := make([]u8, W * H * 4)
	defer delete(cpu_rw)
	copy(cpu_rw, rw_init)
	cpu_hist: [8]u32
	scratch: oksl.Scratch
	defer oksl.scratch_destroy(&scratch)
	oksl.run_compute(&m.program, push_bytes, {2, 2, 1}, &scratch, {
		spans  = {{base = hb.addr, bytes = slice.to_bytes(cpu_hist[:])}},
		images = {
			0 = {data = cpu_out, width = W, height = H, format = .Rgba8},
			1 = {data = cpu_rw, width = W, height = H, format = .Rgba8},
		},
	})

	max_u8 := 0
	for i in 0 ..< len(cpu_out) {
		max_u8 = max(max_u8, abs(int(gpu_out[i]) - int(cpu_out[i])))
	}
	max_rw_u8 := 0
	for i in 0 ..< len(cpu_rw) {
		max_rw_u8 = max(max_rw_u8, abs(int(gpu_rw[i]) - int(cpu_rw[i])))
	}
	hist_ok := true
	for i in 0 ..< 8 {
		if gpu_hist[i] != cpu_hist[i] {
			fmt.eprintfln("[%s] compute hist[%d]: gpu=%d cpu=%d", ctx.device_name, i, gpu_hist[i], cpu_hist[i])
			hist_ok = false
		}
	}
	fmt.printfln("[%s] compute storage+hist parity: wo_rgba8=%d (<=1), rw_rgba8=%d (<=1), hist_exact=%v", ctx.device_name, max_u8, max_rw_u8, hist_ok)
	return max_u8 <= 1 && max_rw_u8 <= 1 && hist_ok
}

NV12_OPLAT_SRC :: #load("../../testdata/oplat/nv12.comp", string)

check_compute_nv12 :: proc(ctx: ^Vk_Ctx) -> bool {
	Nv12Push :: struct {
		source:      u32,
		destination: u64,
		ky:          [4]i32,
		ku:          [4]i32,
		kv:          [4]i32,
		size:        [4]u32,
	}
	m, errs, ok := oksl.compile(NV12_OPLAT_SRC, {profile = .Glsl, stage = .Compute, layout = .Oplat})
	defer oksl.destroy(m)
	if !ok {
		fmt.eprint(oksl.format_errors(errs))
		return false
	}
	pipe := create_comp_pipe(ctx, m.spirv) or_return
	defer vk.DestroyPipeline(ctx.device, pipe, nil)

	W, H :: 34, 18
	Y_STRIDE :: 40
	CHROMA_OFFSET :: Y_STRIDE * H
	OUT_BYTES :: CHROMA_OFFSET + Y_STRIDE * (H / 2)

	rgba := make([]u8, W * H * 4)
	defer delete(rgba)
	for y in 0 ..< H {
		for x in 0 ..< W {
			i := (y * W + x) * 4
			rgba[i + 0] = u8((x * 37 + y * 13 + 7) & 0xFF)
			rgba[i + 1] = u8((x * 19 + y * 53 + 101) & 0xFF)
			rgba[i + 2] = u8((x * 71 + y * 29 + 211) & 0xFF)
			rgba[i + 3] = 255
		}
	}
	img := oksl.Channel_Image{format = .Rgba8, pixels = rgba, width = W, height = H, stride = W * 4}
	vtex := upload_channel_img(ctx, img) or_return
	defer img_destroy(ctx, &vtex)
	SLOT :: 5
	set_sampled_slot(ctx, SLOT, &vtex)
	defer clear_sampled_slot(ctx, SLOT)

	dst_buf := buf_create(ctx, OUT_BYTES, true) or_return
	defer buf_destroy(ctx, &dst_buf)
	slice.zero(([^]u8)(dst_buf.cpu)[:OUT_BYTES])

	np := Nv12Push{
		source      = 0x0007_0000 | SLOT,
		destination = dst_buf.addr,
		ky          = {12000, 40300, 4100, (16 << 16) + (1 << 15)},
		ku          = {-6500, -21800, 28300, (128 << 18) + (1 << 17)},
		kv          = {28300, -25700, -2600, 255},
		size        = {W, H, Y_STRIDE, CHROMA_OFFSET},
	}
	push_bytes := slice.bytes_from_ptr(&np, size_of(np))

	gx := u32(((Y_STRIDE / 8) + 7) / 8)
	gy := u32(((H / 2) + 7) / 8)
	record_begin(ctx) or_return
	vk.CmdBindPipeline(ctx.cmd, .COMPUTE, pipe)
	push_bytes_cmd(ctx, push_bytes)
	vk.CmdDispatch(ctx.cmd, gx, gy, 1)
	barrier_all(ctx.cmd)
	submit_wait(ctx) or_return

	gpu_out := ([^]u8)(dst_buf.cpu)[:OUT_BYTES]
	cpu_words := make([]u32, OUT_BYTES / 4)
	defer delete(cpu_words)
	cpu_out := slice.to_bytes(cpu_words)
	textures := [6]oksl.Channel_Image{}
	textures[SLOT] = img
	scratch: oksl.Scratch
	defer oksl.scratch_destroy(&scratch)
	oksl.run_compute(&m.program, push_bytes, {int(gx), int(gy), 1}, &scratch, {
		textures = textures[:],
		spans    = {{base = np.destination, bytes = cpu_out}},
	})

	max_diff, diffs := 0, 0
	for y in 0 ..< H {
		for x in 0 ..< W {
			idx := y * Y_STRIDE + x
			d := abs(int(gpu_out[idx]) - int(cpu_out[idx]))
			if d > 0 {
				diffs += 1
			}
			max_diff = max(max_diff, d)
		}
	}
	for y in 0 ..< H / 2 {
		for x in 0 ..< W {
			idx := CHROMA_OFFSET + y * Y_STRIDE + x
			d := abs(int(gpu_out[idx]) - int(cpu_out[idx]))
			if d > 0 {
				diffs += 1
			}
			max_diff = max(max_diff, d)
		}
	}
	fmt.printfln("[%s] compute nv12 parity: max_diff=%d (<=1), differing_bytes=%d", ctx.device_name, max_diff, diffs)
	return max_diff <= 1
}

// ---- Check 8: Part A matrices behind pointers + matrix arrays --------------------------

Inst_PA :: struct {
	model:  matrix[4, 4]f32,
	normal: matrix[3, 3]f32,
	uv:     matrix[2, 2]f32,
	tint:   [4]f32,
}

Shadow_Extra_PA :: struct {
	shadow: [4]matrix[4, 4]f32,
	m:      [2]matrix[3, 3]f32,
}

Draw_PA :: struct {
	verts:  u64,
	insts:  u64,
	extras: u64,
	m2:     [2]matrix[2, 2]f32,
	si:     i32,
	mi:     i32,
}

#assert(size_of(Inst_PA) == 144)
#assert(align_of(Inst_PA) == 16)
#assert(offset_of(Inst_PA, model) == 0)
#assert(offset_of(Inst_PA, normal) == 64)
#assert(offset_of(Inst_PA, uv) == 104)
#assert(offset_of(Inst_PA, tint) == 120)
#assert(size_of(Shadow_Extra_PA) == 336)
#assert(align_of(Shadow_Extra_PA) == 16)
#assert(offset_of(Shadow_Extra_PA, shadow) == 0)
#assert(offset_of(Shadow_Extra_PA, m) == 256)
#assert(size_of(Draw_PA) == 64)
#assert(align_of(Draw_PA) == 8)

PA_VS_SRC :: `#version 300 es
precision highp float;
struct Vertex_R2 {
	vec3 pos;
	vec2 uv;
};
struct Inst_PA {
	mat4 model;
	mat3 normal;
	mat2 uv;
	vec4 tint;
};
struct Shadow_Extra_PA {
	mat4 shadow[4];
	mat3 m[2];
};
push Draw_PA {
	readonly Vertex_R2*       verts;
	readonly Inst_PA*         insts;
	readonly Shadow_Extra_PA* extras;
	mat2 m2[2];
	int  si;
	int  mi;
} draw;
layout(location = 0) out vec4 v_col;
void main() {
	Vertex_R2 v = draw.verts[gl_VertexID];
	Inst_PA ins = draw.insts[gl_InstanceID];
	int idx_s = (draw.si + gl_InstanceID) & 3;
	int idx_m = (draw.mi + gl_InstanceID) & 1;
	vec4 world = ins.model * vec4(v.pos, 1.0);
	gl_Position = draw.extras[0].shadow[idx_s] * world;
	vec3 n = (ins.normal * draw.extras[0].m[idx_m]) * vec3(0.4, 0.3, 0.5);
	vec2 u = draw.m2[idx_m] * (ins.uv * v.uv);
	vec4 sc = draw.extras[0].shadow[idx_s] * vec4(0.2, 0.3, 0.1, 1.0) + draw.extras[0].shadow[(idx_s + 2) & 3] * vec4(0.1, 0.2, 0.4, 1.0);
	v_col = vec4(clamp(ins.tint.rgb + n * 0.2 + vec3(u, 0.0) * 0.15 + sc.rgb * 0.25, 0.0, 1.0), ins.tint.a);
}
`

PA_FS_SRC :: `#version 300 es
precision highp float;
struct Vertex_R2 {
	vec3 pos;
	vec2 uv;
};
struct Inst_PA {
	mat4 model;
	mat3 normal;
	mat2 uv;
	vec4 tint;
};
struct Shadow_Extra_PA {
	mat4 shadow[4];
	mat3 m[2];
};
push Draw_PA {
	readonly Vertex_R2*       verts;
	readonly Inst_PA*         insts;
	readonly Shadow_Extra_PA* extras;
	mat2 m2[2];
	int  si;
	int  mi;
} draw;
layout(location = 0) in vec4 v_col;
layout(location = 0) out vec4 out_color;
void main() {
	out_color = v_col;
}
`

check_pointee_matrices :: proc(ctx: ^Vk_Ctx) -> bool {
	p, errs, ok := oksl.compile_pipeline({vertex = PA_VS_SRC, fragment = PA_FS_SRC}, {layout = .Oplat})
	defer oksl.destroy_pipeline(p)
	if !ok {
		fmt.eprint(oksl.format_errors(errs))
		return false
	}

	verts := [4]Vertex_R2{
		{pos = {-1, -1, 0.25}, uv = {0.2, 0.4}},
		{pos = {1, -1, 0.25}, uv = {0.8, 0.4}},
		{pos = {1, 1, 0.25}, uv = {0.8, 0.9}},
		{pos = {-1, 1, 0.25}, uv = {0.2, 0.9}},
	}
	indices := [6]u16{0, 1, 2, 0, 2, 3}
	insts := [2]Inst_PA{
		{
			model = matrix[4, 4]f32{0.5, 0, 0, -0.5,  0, 1, 0, 0,  0, 0, 1, 0,  0, 0, 0, 1},
			normal = matrix[3, 3]f32{0.5, 0.1, 0,  0, 0.6, 0.1,  0.2, 0, 0.4},
			uv = matrix[2, 2]f32{0.6, 0.2,  -0.1, 0.7},
			tint = {0.15, 0.25, 0.35, 1.0},
		},
		{
			model = matrix[4, 4]f32{0.5, 0, 0, 0.5,  0, 1, 0, 0,  0, 0, 1, 0,  0, 0, 0, 1},
			normal = matrix[3, 3]f32{0.2, 0.4, 0,  0.1, 0.3, 0.2,  0, 0.5, 0.6},
			uv = matrix[2, 2]f32{0.4, -0.2,  0.3, 0.8},
			tint = {0.45, 0.15, 0.2, 1.0},
		},
	}
	extra := Shadow_Extra_PA{
		shadow = {
			0 = matrix[4, 4]f32{0.8, 0.2, 0, 0.1,  0, 0.9, 0.1, -0.05,  0.1, 0, 0.7, 0.2,  0, 0, 0, 1},
			1 = matrix[4, 4]f32{1, 0, 0, 0.05,  0, 0.85, 0, -0.05,  0, 0, 0.9, 0.1,  0, 0, 0, 1},
			2 = matrix[4, 4]f32{0.9, 0, 0, -0.05,  0, 0.75, 0, 0.05,  0, 0, 0.8, 0.15,  0, 0, 0, 1},
			3 = matrix[4, 4]f32{0.7, -0.1, 0, 0.2,  0.1, 0.6, 0, 0.15,  0, 0.2, 0.5, 0.1,  0, 0, 0, 1},
		},
		m = {
			0 = matrix[3, 3]f32{0.8, 0.2, 0,  0, 0.9, 0.1,  0.1, 0, 0.7},
			1 = matrix[3, 3]f32{0.6, 0, 0.3,  0.2, 0.7, 0,  0, 0.3, 0.8},
		},
	}

	v_bytes := slice.bytes_from_ptr(&verts[0], size_of(verts))
	i_bytes := slice.bytes_from_ptr(&insts[0], size_of(insts))
	e_bytes := slice.bytes_from_ptr(&extra, size_of(extra))
	vb := buf_create_bytes(ctx, v_bytes) or_return
	defer buf_destroy(ctx, &vb)
	inb := buf_create_bytes(ctx, i_bytes) or_return
	defer buf_destroy(ctx, &inb)
	eb := buf_create_bytes(ctx, e_bytes) or_return
	defer buf_destroy(ctx, &eb)
	ib := buf_create_bytes(ctx, slice.bytes_from_ptr(&indices[0], size_of(indices))) or_return
	defer buf_destroy(ctx, &ib)

	W, H :: 16, 16
	rt := img_create(ctx, W, H, .R8G8B8A8_UNORM, {.COLOR}, {.COLOR_ATTACHMENT, .TRANSFER_SRC}) or_return
	defer img_destroy(ctx, &rt)
	pipe := create_gfx_pipe(ctx, p.vertex.spirv, p.fragment.spirv) or_return
	defer vk.DestroyPipeline(ctx.device, pipe, nil)

	draw := Draw_PA{
		verts  = vb.addr,
		insts  = inb.addr,
		extras = eb.addr,
		m2 = {
			0 = matrix[2, 2]f32{1, 0.25,  -0.2, 0.8},
			1 = matrix[2, 2]f32{0.7, 0.3,  0.1, 0.9},
		},
		si = 1,
		mi = 1,
	}
	push_bytes := slice.bytes_from_ptr(&draw, size_of(draw))

	record_begin(ctx) or_return
	barrier_img_init(ctx.cmd, &rt)
	pass_begin(ctx, &rt, {0, 0, 0, 1})
	vk.CmdBindPipeline(ctx.cmd, .GRAPHICS, pipe)
	push_bytes_cmd(ctx, push_bytes)
	vk.CmdBindIndexBuffer(ctx.cmd, ib.buf, 0, .UINT16)
	vk.CmdDrawIndexed(ctx.cmd, len(indices), 2, 0, 0, 0)
	vk.CmdEndRendering(ctx.cmd)
	submit_wait(ctx) or_return

	gpu_px := make([]u8, W * H * 4)
	defer delete(gpu_px)
	readback_img(ctx, &rt, gpu_px) or_return

	spans := []oksl.Gpu_Span{
		{base = draw.verts, bytes = v_bytes},
		{base = draw.insts, bytes = i_bytes},
		{base = draw.extras, bytes = e_bytes},
	}
	scratch: oksl.Scratch
	defer oksl.scratch_destroy(&scratch)
	cpu_px := make([][4]f32, W * H)
	defer delete(cpu_px)
	for &px in cpu_px {
		px = {0, 0, 0, 1}
	}
	for inst_id in 0 ..< 2 {
		vpos: [len(verts)][4]f32
		vvar := make([]f32, len(verts) * p.vertex.varying_floats)
		defer delete(vvar)
		oksl.run_vertex(&p.vertex.program, push_bytes, nil, len(verts), vpos[:], vvar, &scratch, {spans = spans, instance = inst_id})
		x0, x1 := vpos[0].x, vpos[1].x
		y0, y1 := vpos[0].y, vpos[2].y
		c_vals: [4][4]f32
		for vi in 0 ..< 4 {
			c_vals[vi] = {vvar[vi * 4 + 0], vvar[vi * 4 + 1], vvar[vi * 4 + 2], vvar[vi * 4 + 3]}
		}
		for py in 0 ..< H {
			for px in 0 ..< W {
				ndcx := (f32(px) + 0.5) / f32(W) * 2.0 - 1.0
				ndcy := 1.0 - (f32(py) + 0.5) / f32(H) * 2.0
				if ndcx >= x0 && ndcx <= x1 && ndcy >= y0 && ndcy <= y1 {
					tx := (ndcx - x0) / (x1 - x0)
					ty := (ndcy - y0) / (y1 - y0)
					col: [4]f32
					for ch in 0 ..< 4 {
						bot := c_vals[0][ch] * (1 - tx) + c_vals[1][ch] * tx
						top := c_vals[3][ch] * (1 - tx) + c_vals[2][ch] * tx
						col[ch] = bot * (1 - ty) + top * ty
					}
					q_out: [4][4]f32
					q_sh: [1]oksl.Quad_Lanes
					q_orig := [1][2]i32{{i32(px), i32(py)}}
					v_rec := [16]f32{
						col[0], col[0], col[0], col[0],
						col[1], col[1], col[1], col[1],
						col[2], col[2], col[2], col[2],
						col[3], col[3], col[3], col[3],
					}
					tgts := [1][][4]f32{q_out[:]}
					oksl.run_fragment(&p.fragment.program, push_bytes, {count = 1, origin = q_orig[:], varyings = v_rec[:]}, tgts[:], q_sh[:], &scratch, {spans = spans})
					cpu_px[py * W + px] = q_out[0]
				}
			}
		}
	}

	max_diff := 0
	for i in 0 ..< W * H {
		for ch in 0 ..< 4 {
			cb := u8(clamp(int(cpu_px[i][ch] * 255.0 + 0.5), 0, 255))
			max_diff = max(max_diff, abs(int(gpu_px[i * 4 + ch]) - int(cb)))
		}
	}
	if max_diff > 2 {
		for y in 0 ..< H {
			for x in 0 ..< W {
				o := (y * W + x) * 4
				cb := [4]u8{
					u8(clamp(int(cpu_px[y * W + x][0] * 255.0 + 0.5), 0, 255)),
					u8(clamp(int(cpu_px[y * W + x][1] * 255.0 + 0.5), 0, 255)),
					u8(clamp(int(cpu_px[y * W + x][2] * 255.0 + 0.5), 0, 255)),
					u8(clamp(int(cpu_px[y * W + x][3] * 255.0 + 0.5), 0, 255)),
				}
				for ch in 0 ..< 4 {
					if abs(int(gpu_px[o + ch]) - int(cb[ch])) > 2 {
						fmt.eprintfln("  pa_mats (%d,%d) gpu=%v cpu=%v", x, y, gpu_px[o:o+4], cb)
						break
					}
				}
			}
		}
	}
	fmt.printfln("[%s] pointee matrices + arrays parity: max_diff=%d (<=2)", ctx.device_name, max_diff)
	return max_diff <= 2
}

check_pointee_handles :: proc(ctx: ^Vk_Ctx) -> bool {
	vs_src :: #load("../../testdata/oplat/pointee_handles.vert", string)
	fs_src :: #load("../../testdata/oplat/pointee_handles.frag", string)
	pm, errs, ok := oksl.compile_pipeline({vertex = vs_src, fragment = fs_src}, {layout = .Oplat})
	defer oksl.destroy_pipeline(pm)
	if !ok {
		fmt.eprint(oksl.format_errors(errs))
		return false
	}

	TW, TH :: 8, 8
	src_px := make([]u8, TW * TH * 4)
	defer delete(src_px)
	for y in 0 ..< TH {
		for x in 0 ..< TW {
			i := (y * TW + x) * 4
			src_px[i + 0] = u8(20 + x * 30)
			src_px[i + 1] = u8(235 - y * 25)
			src_px[i + 2] = u8(((x * 7 + y * 3) & 7) * 32)
			src_px[i + 3] = 255
		}
	}
	n_levels := oksl.channel_level_count(TW, TH)
	backing := make([]u8, oksl.channel_levels_bytes(.Rgba8, 4, TW, TH, n_levels, 1))
	defer delete(backing)
	levels: [oksl.CHANNEL_MAX_LEVELS]oksl.Channel_Level
	oksl.channel_levels_layout(levels[:n_levels - 1], backing, .Rgba8, 4, TW, TH, 1)
	img := oksl.Channel_Image{format = .Rgba8, pixels = src_px, width = TW, height = TH, stride = TW * 4, levels = levels[:n_levels - 1]}
	oksl.channel_build_levels(img)

	vtex := upload_channel_img(ctx, img) or_return
	defer img_destroy(ctx, &vtex)
	SLOT :: 1
	set_sampled_slot(ctx, SLOT, &vtex)
	defer clear_sampled_slot(ctx, SLOT)

	Ph_Vertex :: struct { pos, uv: [2]f32 }
	Ph_Mat :: struct { albedo, smp: u32, tint: [4]f32 }
	Ph_Push :: struct { mat, verts: u64 }
	#assert(size_of(Ph_Vertex) == 16)
	#assert(size_of(Ph_Mat) == 24)
	#assert(size_of(Ph_Push) == 16)

	verts := [6]Ph_Vertex{
		{{-1, 1}, {0, 0}}, {{-1, -1}, {0, 1}}, {{1, -1}, {1, 1}},
		{{-1, 1}, {0, 0}}, {{1, -1}, {1, 1}}, {{1, 1}, {1, 0}},
	}
	mat := Ph_Mat{
		albedo = 0x0015_0000 | SLOT,
		smp    = 0x002B_0000 | 0,
		tint   = {0.85, 0.9, 0.75, 1.0},
	}
	vb := buf_create_bytes(ctx, slice.bytes_from_ptr(&verts[0], size_of(verts))) or_return
	defer buf_destroy(ctx, &vb)
	mb := buf_create_bytes(ctx, slice.bytes_from_ptr(&mat, size_of(mat))) or_return
	defer buf_destroy(ctx, &mb)

	p := Ph_Push{mat = mb.addr, verts = vb.addr}
	push_bytes := slice.bytes_from_ptr(&p, size_of(p))

	W, H :: 16, 16
	rt := img_create(ctx, W, H, .R8G8B8A8_UNORM, {.COLOR}, {.COLOR_ATTACHMENT, .TRANSFER_SRC}) or_return
	defer img_destroy(ctx, &rt)
	pipe := create_gfx_pipe(ctx, pm.vertex.spirv, pm.fragment.spirv) or_return
	defer vk.DestroyPipeline(ctx.device, pipe, nil)

	record_begin(ctx) or_return
	barrier_img_init(ctx.cmd, &rt)
	pass_begin(ctx, &rt, {0, 0, 0, 1})
	vk.CmdBindPipeline(ctx.cmd, .GRAPHICS, pipe)
	push_bytes_cmd(ctx, push_bytes)
	vk.CmdDraw(ctx.cmd, 6, 1, 0, 0)
	vk.CmdEndRendering(ctx.cmd)
	submit_wait(ctx) or_return

	gpu_px := make([]u8, W * H * 4)
	defer delete(gpu_px)
	readback_img(ctx, &rt, gpu_px) or_return

	textures := [2]oksl.Channel_Image{}
	textures[SLOT] = img
	spans := [2]oksl.Gpu_Span{
		{base = mb.addr, bytes = slice.bytes_from_ptr(&mat, size_of(mat))},
		{base = vb.addr, bytes = slice.bytes_from_ptr(&verts[0], size_of(verts))},
	}
	scratch: oksl.Scratch
	defer oksl.scratch_destroy(&scratch)
	cpu_px := make([]u8, W * H * 4)
	defer delete(cpu_px)
	oksl.run(&pm.fragment.program, push_bytes, W, H, cpu_px, W * 4, &scratch, {spans = spans[:], textures = textures[:], samplers = oksl.OPLAT_SAMPLERS[:]})

	max_diff := 0
	for i in 0 ..< len(cpu_px) {
		max_diff = max(max_diff, abs(int(gpu_px[i]) - int(cpu_px[i])))
	}
	fmt.printfln("[%s] pointee_handles parity: max_diff=%d (<=2)", ctx.device_name, max_diff)
	return max_diff <= 2
}

check_pointee_handle_arrays :: proc(ctx: ^Vk_Ctx) -> bool {
	vs_src :: `#version 300 es
struct Vertex { vec2 pos; vec2 uv; };
struct Mat { vec4 tint; texture2D maps[4]; sampler smp; };
push P { readonly Mat* mat; readonly Vertex* verts; } d;
layout(location = 0) out vec2 v_uv;
void main() {
	Vertex v = d.verts[gl_VertexID];
	v_uv = v.uv;
	gl_Position = vec4(v.pos, 0.0, 1.0);
}
`
	fs_src :: `#version 300 es
precision highp float;
struct Vertex { vec2 pos; vec2 uv; };
struct Mat { vec4 tint; texture2D maps[4]; sampler smp; };
push P { readonly Mat* mat; readonly Vertex* verts; } d;
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 fragColor;
void main() {
	vec4 c1 = texture(d.mat[0].maps[1], d.mat[0].smp, v_uv);
	vec4 c3 = texture(d.mat[0].maps[3], d.mat[0].smp, v_uv);
	fragColor = 0.5 * (c1 + c3) * d.mat[0].tint;
}
`
	pm, errs, ok := oksl.compile_pipeline({vertex = vs_src, fragment = fs_src}, {layout = .Oplat})
	defer oksl.destroy_pipeline(pm)
	if !ok {
		fmt.eprint(oksl.format_errors(errs))
		return false
	}

	TW, TH :: 8, 8
	n_levels := oksl.channel_level_count(TW, TH)
	lvl_bytes := oksl.channel_levels_bytes(.Rgba8, 4, TW, TH, n_levels, 1)
	src_px: [4][]u8
	backing: [4][]u8
	levels: [4][oksl.CHANNEL_MAX_LEVELS]oksl.Channel_Level
	imgs: [4]oksl.Channel_Image
	vtex: [4]Vk_Img
	vtex_ok: [4]bool
	defer {
		for k in 0 ..< 4 {
			delete(src_px[k])
			delete(backing[k])
			if vtex_ok[k] {
				clear_sampled_slot(ctx, k + 1)
				img_destroy(ctx, &vtex[k])
			}
		}
	}
	for k in 0 ..< 4 {
		src_px[k] = make([]u8, TW * TH * 4)
		for y in 0 ..< TH {
			for x in 0 ..< TW {
				i := (y * TW + x) * 4
				switch k {
				case 0:
					src_px[k][i + 0] = 250
					src_px[k][i + 1] = 20
					src_px[k][i + 2] = 20
				case 1:
					src_px[k][i + 0] = u8(30 + x * 28)
					src_px[k][i + 1] = u8(220 - y * 24)
					src_px[k][i + 2] = u8(40 + ((x + y) & 7) * 24)
				case 2:
					src_px[k][i + 0] = 20
					src_px[k][i + 1] = 240
					src_px[k][i + 2] = 20
				case 3:
					src_px[k][i + 0] = u8(230 - y * 24)
					src_px[k][i + 1] = u8(24 + x * 28)
					src_px[k][i + 2] = u8(210 - ((x * 3 + y) & 7) * 24)
				}
				src_px[k][i + 3] = 255
			}
		}
		backing[k] = make([]u8, lvl_bytes)
		oksl.channel_levels_layout(levels[k][:n_levels - 1], backing[k], .Rgba8, 4, TW, TH, 1)
		imgs[k] = oksl.Channel_Image{format = .Rgba8, pixels = src_px[k], width = TW, height = TH, stride = TW * 4, levels = levels[k][:n_levels - 1]}
		oksl.channel_build_levels(imgs[k])
		vtex[k] = upload_channel_img(ctx, imgs[k]) or_return
		vtex_ok[k] = true
		set_sampled_slot(ctx, k + 1, &vtex[k])
	}

	Pha_Vertex :: struct { pos, uv: [2]f32 }
	Pha_Mat :: struct { tint: [4]f32, maps: [4]u32, smp: u32 }
	Pha_Push :: struct { mat, verts: u64 }
	#assert(size_of(Pha_Mat) == 36)
	#assert(align_of(Pha_Mat) == 4)
	#assert(offset_of(Pha_Mat, tint) == 0)
	#assert(offset_of(Pha_Mat, maps) == 16)
	#assert(offset_of(Pha_Mat, smp) == 32)

	verts := [6]Pha_Vertex{
		{{-1, 1}, {0, 0}}, {{-1, -1}, {0, 1}}, {{1, -1}, {1, 1}},
		{{-1, 1}, {0, 0}}, {{1, -1}, {1, 1}}, {{1, 1}, {1, 0}},
	}
	mat := Pha_Mat{
		tint = {0.85, 0.9, 0.75, 1.0},
		maps = {0x0011_0000 | 1, 0x0022_0000 | 2, 0x0033_0000 | 3, 0x0044_0000 | 4},
		smp  = 0x0055_0000 | 0,
	}
	vb := buf_create_bytes(ctx, slice.bytes_from_ptr(&verts[0], size_of(verts))) or_return
	defer buf_destroy(ctx, &vb)
	mb := buf_create_bytes(ctx, slice.bytes_from_ptr(&mat, size_of(mat))) or_return
	defer buf_destroy(ctx, &mb)

	p := Pha_Push{mat = mb.addr, verts = vb.addr}
	push_bytes := slice.bytes_from_ptr(&p, size_of(p))

	W, H :: 16, 16
	rt := img_create(ctx, W, H, .R8G8B8A8_UNORM, {.COLOR}, {.COLOR_ATTACHMENT, .TRANSFER_SRC}) or_return
	defer img_destroy(ctx, &rt)
	pipe := create_gfx_pipe(ctx, pm.vertex.spirv, pm.fragment.spirv) or_return
	defer vk.DestroyPipeline(ctx.device, pipe, nil)

	record_begin(ctx) or_return
	barrier_img_init(ctx.cmd, &rt)
	pass_begin(ctx, &rt, {0, 0, 0, 0})
	vk.CmdBindPipeline(ctx.cmd, .GRAPHICS, pipe)
	push_bytes_cmd(ctx, push_bytes)
	vk.CmdDraw(ctx.cmd, 6, 1, 0, 0)
	vk.CmdEndRendering(ctx.cmd)
	submit_wait(ctx) or_return

	gpu_px := make([]u8, W * H * 4)
	defer delete(gpu_px)
	readback_img(ctx, &rt, gpu_px) or_return

	textures := [5]oksl.Channel_Image{}
	for k in 0 ..< 4 {
		textures[k + 1] = imgs[k]
	}
	spans := [2]oksl.Gpu_Span{
		{base = mb.addr, bytes = slice.bytes_from_ptr(&mat, size_of(mat))},
		{base = vb.addr, bytes = slice.bytes_from_ptr(&verts[0], size_of(verts))},
	}
	scratch: oksl.Scratch
	defer oksl.scratch_destroy(&scratch)
	cpu_px := make([]u8, W * H * 4)
	defer delete(cpu_px)
	oksl.run(&pm.fragment.program, push_bytes, W, H, cpu_px, W * 4, &scratch, {spans = spans[:], textures = textures[:], samplers = oksl.OPLAT_SAMPLERS[:]})

	max_diff := 0
	for i in 0 ..< len(cpu_px) {
		max_diff = max(max_diff, abs(int(gpu_px[i]) - int(cpu_px[i])))
	}
	fmt.printfln("[%s] pointee_handle_arrays parity: max_diff=%d (<=2)", ctx.device_name, max_diff)
	return max_diff <= 2
}

check_ptr_neg_index :: proc(ctx: ^Vk_Ctx) -> bool {
	vs_src :: `#version 300 es
push PNI_Push {
	readonly vec4* rows;
	readonly uint* buf;
	uint base;
	int neg_i;
	uint wrap_s;
	uint ok_s;
} u;
void main() {
	vec2 pos[6] = vec2[6](
		vec2(-1.0,  1.0), vec2(-1.0, -1.0), vec2( 1.0, -1.0),
		vec2(-1.0,  1.0), vec2( 1.0, -1.0), vec2( 1.0,  1.0)
	);
	gl_Position = vec4(pos[gl_VertexID], 0.0, 1.0);
}
`
	fs_src :: `#version 300 es
precision highp float;
push PNI_Push {
	readonly vec4* rows;
	readonly uint* buf;
	uint base;
	int neg_i;
	uint wrap_s;
	uint ok_s;
} u;
layout(location = 0) out vec4 fragColor;
vec4 Q(int i) { return u.rows[u.base + uint(i)]; }
uint rd(uint i) { return u.buf[i]; }
void main() {
	uint off = uint(u.neg_i);
	vec4 a = u.rows[u.base + uint(u.neg_i)];
	vec4 b = Q(-2);
	vec4 c = u.rows[u.base + off];
	uint d = rd(u.wrap_s + 1u);
	uint e = rd(u.ok_s + 1u);
	uint f = rd(u.base - 6u);
	fragColor = vec4(a.x * 0.25 + b.y * 0.25 + c.z * 0.25, float(d + e + f) / 255.0, a.w, 1.0);
}
`
	p, errs, ok := oksl.compile_pipeline({vertex = vs_src, fragment = fs_src}, {layout = .Oplat})
	defer oksl.destroy_pipeline(p)
	if !ok {
		fmt.eprint(oksl.format_errors(errs))
		return false
	}

	Pni_Push :: struct {
		rows:   u64,
		buf:    u64,
		base:   u32,
		neg_i:  i32,
		wrap_s: u32,
		ok_s:   u32,
	}
	rows := [16][4]f32{}
	rows[8] = {0.1, 0.8, 0.2, 1.0} // Q(-2) at base=10 -> index 8
	rows[9] = {0.6, 0.2, 0.4, 0.9} // base + uint(-1) -> index 9 (also off = uint(-1))
	words := [8]u32{40, 10, 20, 30, 50, 60, 70, 80} // d: buf[0]=40, e: buf[3]=30, f: buf[4]=50

	rb := buf_create_bytes(ctx, slice.bytes_from_ptr(&rows[0], size_of(rows))) or_return
	defer buf_destroy(ctx, &rb)
	bb := buf_create_bytes(ctx, slice.bytes_from_ptr(&words[0], size_of(words))) or_return
	defer buf_destroy(ctx, &bb)

	push_val := Pni_Push{
		rows   = rb.addr,
		buf    = bb.addr,
		base   = 10,
		neg_i  = -1,
		wrap_s = 0xFFFF_FFFF,
		ok_s   = 2,
	}
	push_bytes := slice.bytes_from_ptr(&push_val, size_of(push_val))

	W, H :: 16, 16
	rt := img_create(ctx, W, H, .R8G8B8A8_UNORM, {.COLOR}, {.COLOR_ATTACHMENT, .TRANSFER_SRC}) or_return
	defer img_destroy(ctx, &rt)
	pipe := create_gfx_pipe(ctx, p.vertex.spirv, p.fragment.spirv) or_return
	defer vk.DestroyPipeline(ctx.device, pipe, nil)

	record_begin(ctx) or_return
	barrier_img_init(ctx.cmd, &rt)
	pass_begin(ctx, &rt, {0, 0, 0, 0})
	vk.CmdBindPipeline(ctx.cmd, .GRAPHICS, pipe)
	push_bytes_cmd(ctx, push_bytes)
	vk.CmdDraw(ctx.cmd, 6, 1, 0, 0)
	vk.CmdEndRendering(ctx.cmd)
	submit_wait(ctx) or_return

	gpu_px := make([]u8, W * H * 4)
	defer delete(gpu_px)
	readback_img(ctx, &rt, gpu_px) or_return

	spans := [2]oksl.Gpu_Span{
		{base = rb.addr, bytes = slice.bytes_from_ptr(&rows[0], size_of(rows))},
		{base = bb.addr, bytes = slice.bytes_from_ptr(&words[0], size_of(words))},
	}
	scratch: oksl.Scratch
	defer oksl.scratch_destroy(&scratch)
	cpu_px := make([]u8, W * H * 4)
	defer delete(cpu_px)
	oksl.run(&p.fragment.program, push_bytes, W, H, cpu_px, W * 4, &scratch, {spans = spans[:]})

	max_diff := 0
	for i in 0 ..< len(cpu_px) {
		max_diff = max(max_diff, abs(int(gpu_px[i]) - int(cpu_px[i])))
	}
	fmt.printfln("[%s] ptr_neg_index parity: max_diff=%d (<=1)", ctx.device_name, max_diff)
	return max_diff <= 1
}

check_inlined_pointee_handle :: proc(ctx: ^Vk_Ctx) -> bool {
	vs_src :: `#version 300 es
struct Blk {
	vec4 tint;
	texture2D maps[3];
	sampler smp;
};
push Iph_Push {
	readonly Blk* block;
	readonly vec4* weights;
	uint base;
	int neg_i;
} u;
void main() {
	vec2 pos[6] = vec2[6](
		vec2(-1.0,  1.0), vec2(-1.0, -1.0), vec2( 1.0, -1.0),
		vec2(-1.0,  1.0), vec2( 1.0, -1.0), vec2( 1.0,  1.0)
	);
	gl_Position = vec4(pos[gl_VertexID], 0.0, 1.0);
}
`
	fs_src :: `#version 300 es
precision highp float;
precision highp int;
struct Blk {
	vec4 tint;
	texture2D maps[3];
	sampler smp;
};
push Iph_Push {
	readonly Blk* block;
	readonly vec4* weights;
	uint base;
	int neg_i;
} u;
layout(location = 0) out vec4 fragColor;
vec4 at(ivec2 p) { return texelFetch(u.block[0].maps[2], p, 0); }
vec4 sample_at(vec2 uv) { return textureLod(u.block[0].maps[1], u.block[0].smp, uv, 0.0); }
vec4 weighted(ivec2 p, int i) { return texelFetch(u.block[0].maps[0], p, 0) * u.weights[u.base + uint(i)]; }
void main() {
	ivec2 p = ivec2(gl_FragCoord.xy) & ivec2(7);
	vec2 uv = gl_FragCoord.xy / 16.0;
	fragColor = (0.4 * at(p) + 0.35 * sample_at(uv) + 0.25 * weighted(p, u.neg_i)) * u.block[0].tint;
}
`
	pm, errs, ok := oksl.compile_pipeline({vertex = vs_src, fragment = fs_src}, {layout = .Oplat})
	defer oksl.destroy_pipeline(pm)
	if !ok {
		fmt.eprint(oksl.format_errors(errs))
		return false
	}

	TW, TH :: 8, 8
	n_levels := oksl.channel_level_count(TW, TH)
	lvl_bytes := oksl.channel_levels_bytes(.Rgba8, 4, TW, TH, n_levels, 1)
	src_px: [3][]u8
	backing: [3][]u8
	levels: [3][oksl.CHANNEL_MAX_LEVELS]oksl.Channel_Level
	imgs: [3]oksl.Channel_Image
	vtex: [3]Vk_Img
	vtex_ok: [3]bool
	defer {
		for k in 0 ..< 3 {
			delete(src_px[k])
			delete(backing[k])
			if vtex_ok[k] {
				clear_sampled_slot(ctx, k + 1)
				img_destroy(ctx, &vtex[k])
			}
		}
	}
	for k in 0 ..< 3 {
		src_px[k] = make([]u8, TW * TH * 4)
		for y in 0 ..< TH {
			for x in 0 ..< TW {
				i := (y * TW + x) * 4
				switch k {
				case 0:
					src_px[k][i + 0] = u8(210 - y * 20)
					src_px[k][i + 1] = u8(40 + x * 24)
					src_px[k][i + 2] = u8(80)
				case 1:
					src_px[k][i + 0] = u8(30 + x * 28)
					src_px[k][i + 1] = u8(220 - y * 24)
					src_px[k][i + 2] = u8(40 + ((x + y) & 7) * 24)
				case 2:
					src_px[k][i + 0] = u8(240 - x * 24)
					src_px[k][i + 1] = u8(50 + y * 24)
					src_px[k][i + 2] = u8(190)
				}
				src_px[k][i + 3] = 255
			}
		}
		backing[k] = make([]u8, lvl_bytes)
		oksl.channel_levels_layout(levels[k][:n_levels - 1], backing[k], .Rgba8, 4, TW, TH, 1)
		imgs[k] = oksl.Channel_Image{format = .Rgba8, pixels = src_px[k], width = TW, height = TH, stride = TW * 4, levels = levels[k][:n_levels - 1]}
		oksl.channel_build_levels(imgs[k])
		vtex[k] = upload_channel_img(ctx, imgs[k]) or_return
		vtex_ok[k] = true
		set_sampled_slot(ctx, k + 1, &vtex[k])
	}

	Iph_Blk :: struct { tint: [4]f32, maps: [3]u32, smp: u32 }
	Iph_Push :: struct { block: u64, weights: u64, base: u32, neg_i: i32 }
	#assert(size_of(Iph_Blk) == 32)
	#assert(offset_of(Iph_Blk, maps) == 16)
	#assert(offset_of(Iph_Blk, smp) == 28)

	blk := Iph_Blk{
		tint = {0.9, 0.85, 0.95, 1.0},
		maps = {0x0011_0000 | 1, 0x0022_0000 | 2, 0x0033_0000 | 3},
		smp  = 0x0055_0000 | 0,
	}
	weights := [6][4]f32{}
	weights[3] = {0.7, 0.9, 0.5, 1.0} // base=4, neg_i=-1 -> index 3

	bb := buf_create_bytes(ctx, slice.bytes_from_ptr(&blk, size_of(blk))) or_return
	defer buf_destroy(ctx, &bb)
	wb := buf_create_bytes(ctx, slice.bytes_from_ptr(&weights[0], size_of(weights))) or_return
	defer buf_destroy(ctx, &wb)

	push_val := Iph_Push{block = bb.addr, weights = wb.addr, base = 4, neg_i = -1}
	push_bytes := slice.bytes_from_ptr(&push_val, size_of(push_val))

	W, H :: 16, 16
	rt := img_create(ctx, W, H, .R8G8B8A8_UNORM, {.COLOR}, {.COLOR_ATTACHMENT, .TRANSFER_SRC}) or_return
	defer img_destroy(ctx, &rt)
	pipe := create_gfx_pipe(ctx, pm.vertex.spirv, pm.fragment.spirv) or_return
	defer vk.DestroyPipeline(ctx.device, pipe, nil)

	record_begin(ctx) or_return
	barrier_img_init(ctx.cmd, &rt)
	pass_begin(ctx, &rt, {0, 0, 0, 0})
	vk.CmdBindPipeline(ctx.cmd, .GRAPHICS, pipe)
	push_bytes_cmd(ctx, push_bytes)
	vk.CmdDraw(ctx.cmd, 6, 1, 0, 0)
	vk.CmdEndRendering(ctx.cmd)
	submit_wait(ctx) or_return

	gpu_px := make([]u8, W * H * 4)
	defer delete(gpu_px)
	readback_img(ctx, &rt, gpu_px) or_return

	textures := [4]oksl.Channel_Image{}
	for k in 0 ..< 3 {
		textures[k + 1] = imgs[k]
	}
	spans := [2]oksl.Gpu_Span{
		{base = bb.addr, bytes = slice.bytes_from_ptr(&blk, size_of(blk))},
		{base = wb.addr, bytes = slice.bytes_from_ptr(&weights[0], size_of(weights))},
	}
	scratch: oksl.Scratch
	defer oksl.scratch_destroy(&scratch)
	cpu_px := make([]u8, W * H * 4)
	defer delete(cpu_px)
	oksl.run(&pm.fragment.program, push_bytes, W, H, cpu_px, W * 4, &scratch, {spans = spans[:], textures = textures[:], samplers = oksl.OPLAT_SAMPLERS[:]})

	max_diff := 0
	for i in 0 ..< len(cpu_px) {
		max_diff = max(max_diff, abs(int(gpu_px[i]) - int(cpu_px[i])))
	}
	fmt.printfln("[%s] inlined_pointee_handle parity: max_diff=%d (<=2)", ctx.device_name, max_diff)
	return max_diff <= 2
}

check_compute_storage_rgba16f :: proc(ctx: ^Vk_Ctx) -> bool {
	src := `#version 310 es
layout(local_size_x = 4, local_size_y = 4, local_size_z = 1) in;
push Storage_F16 {
	layout(rgba16f) writeonly image2D f16_wo;
	layout(rgba16f) image2D f16_rw;
	ivec4* meta;
} c;
void main() {
	ivec2 p = ivec2(gl_GlobalInvocationID.xy);
	ivec2 sz_wo = imageSize(c.f16_wo);
	ivec2 sz_rw = imageSize(c.f16_rw);
	if (p == ivec2(0)) {
		c.meta[0] = ivec4(sz_wo, sz_rw);
	}
	if (p.x < sz_rw.x && p.y < sz_rw.y) {
		vec4 prev = imageLoad(c.f16_rw, p);
		vec4 next = prev * 1.5 + vec4(float(p.x) * 0.25, -float(p.y) * 0.5, 3.5, -0.25);
		imageStore(c.f16_rw, p, next);
		imageStore(c.f16_wo, p, next + vec4(1.0));
	}
}`
	Push_Data :: struct {
		f16_wo, f16_rw: u32,
		meta:           u64,
	}
	m, errs, ok := oksl.compile(src, {profile = .Glsl, stage = .Compute, layout = .Oplat})
	defer oksl.destroy(m)
	if !ok {
		fmt.eprint(oksl.format_errors(errs))
		return false
	}
	pipe := create_comp_pipe(ctx, m.spirv) or_return
	defer vk.DestroyPipeline(ctx.device, pipe, nil)

	W, H :: 8, 8
	f16_wo := img_create(ctx, W, H, .R16G16B16A16_SFLOAT, {.COLOR}, {.STORAGE, .TRANSFER_SRC}) or_return
	defer img_destroy(ctx, &f16_wo)
	f16_rw := img_create(ctx, W, H, .R16G16B16A16_SFLOAT, {.COLOR}, {.STORAGE, .TRANSFER_SRC, .TRANSFER_DST}) or_return
	defer img_destroy(ctx, &f16_rw)

	f16_rw_init := make([][4]f16, W * H)
	defer delete(f16_rw_init)
	for y in 0 ..< H {
		for x in 0 ..< W {
			f16_rw_init[y * W + x] = {f16(-0.5 + f32(x) * 0.25), f16(1.5 - f32(y) * 0.125), f16(0.5), f16(2.0)}
		}
	}
	upload_img_data(ctx, &f16_rw, slice.to_bytes(f16_rw_init)) or_return

	set_storage_slot(ctx, 2, &f16_wo)
	set_storage_slot(ctx, 3, &f16_rw)

	meta_init: [1][4]i32
	mb := buf_create_bytes(ctx, slice.to_bytes(meta_init[:])) or_return
	defer buf_destroy(ctx, &mb)

	push := Push_Data{f16_wo = 2, f16_rw = 3, meta = mb.addr}
	push_bytes := slice.bytes_from_ptr(&push, size_of(push))

	record_begin(ctx) or_return
	barrier_img_init(ctx.cmd, &f16_wo)
	vk.CmdBindPipeline(ctx.cmd, .COMPUTE, pipe)
	push_bytes_cmd(ctx, push_bytes)
	vk.CmdDispatch(ctx.cmd, 2, 2, 1)
	barrier_all(ctx.cmd)
	submit_wait(ctx) or_return

	gpu_f16_wo := make([][4]f16, W * H)
	defer delete(gpu_f16_wo)
	gpu_f16_rw := make([][4]f16, W * H)
	defer delete(gpu_f16_rw)
	readback_img(ctx, &f16_wo, slice.to_bytes(gpu_f16_wo)) or_return
	readback_img(ctx, &f16_rw, slice.to_bytes(gpu_f16_rw)) or_return
	gpu_meta := ([^][4]i32)(mb.cpu)[:1]

	cpu_f16_wo := make([][4]f16, W * H)
	defer delete(cpu_f16_wo)
	cpu_f16_rw := slice.clone(f16_rw_init)
	defer delete(cpu_f16_rw)
	cpu_meta: [1][4]i32
	scratch: oksl.Scratch
	defer oksl.scratch_destroy(&scratch)

	oksl.run_compute(&m.program, push_bytes, {2, 2, 1}, &scratch, {
		spans  = {{base = mb.addr, bytes = slice.to_bytes(cpu_meta[:])}},
		images = {
			2 = {data = slice.to_bytes(cpu_f16_wo), width = W, height = H, format = .Rgba16f},
			3 = {data = slice.to_bytes(cpu_f16_rw), width = W, height = H, format = .Rgba16f},
		},
	})

	max_f16 := f32(0)
	for i in 0 ..< len(cpu_f16_wo) {
		for ch in 0 ..< 4 {
			max_f16 = max(max_f16, math.abs(f32(gpu_f16_wo[i][ch]) - f32(cpu_f16_wo[i][ch])))
			max_f16 = max(max_f16, math.abs(f32(gpu_f16_rw[i][ch]) - f32(cpu_f16_rw[i][ch])))
		}
	}
	meta_ok := gpu_meta[0] == cpu_meta[0]

	// Second & third dispatches: 2-level RGBA16F mip chain matching oplat's level views,
	// with slot S1 holding both the sampled and storage entries for mip level 1, compared against oksl.run_compute.
	mip_src := `#version 310 es
layout(local_size_x = 4, local_size_y = 4, local_size_z = 1) in;
push Mip_2D {
	texture2D src_tex;
	layout(rgba16f) writeonly image2D dst_mip;
} m;
void main() {
	ivec2 p = ivec2(gl_GlobalInvocationID.xy);
	ivec2 sz = imageSize(m.dst_mip);
	if (p.x >= sz.x || p.y >= sz.y) {
		return;
	}
	ivec2 s0 = p * 2;
	vec4 sum = texelFetch(m.src_tex, s0 + ivec2(0, 0), 0)
	         + texelFetch(m.src_tex, s0 + ivec2(1, 0), 0)
	         + texelFetch(m.src_tex, s0 + ivec2(0, 1), 0)
	         + texelFetch(m.src_tex, s0 + ivec2(1, 1), 0);
	imageStore(m.dst_mip, p, sum * 0.25);
}`
	read_mip_src := `#version 310 es
layout(local_size_x = 4, local_size_y = 4, local_size_z = 1) in;
push Read_Mip {
	texture2D src_tex;
	layout(rgba16f) writeonly image2D dst;
} r;
void main() {
	ivec2 p = ivec2(gl_GlobalInvocationID.xy);
	ivec2 sz = imageSize(r.dst);
	if (p.x >= sz.x || p.y >= sz.y) {
		return;
	}
	imageStore(r.dst, p, texelFetch(r.src_tex, p, 0) * 2.0);
}`
	mm, merrs, mok := oksl.compile(mip_src, {profile = .Glsl, stage = .Compute, layout = .Oplat})
	defer oksl.destroy(mm)
	if !mok {
		fmt.eprint(oksl.format_errors(merrs))
		return false
	}
	rm, rerrs, rok := oksl.compile(read_mip_src, {profile = .Glsl, stage = .Compute, layout = .Oplat})
	defer oksl.destroy(rm)
	if !rok {
		fmt.eprint(oksl.format_errors(rerrs))
		return false
	}
	mpipe := create_comp_pipe(ctx, mm.spirv) or_return
	defer vk.DestroyPipeline(ctx.device, mpipe, nil)
	rpipe := create_comp_pipe(ctx, rm.spirv) or_return
	defer vk.DestroyPipeline(ctx.device, rpipe, nil)

	MW, MH :: 8, 8
	MW1, MH1 :: 4, 4
	mip_img := img_create(ctx, MW, MH, .R16G16B16A16_SFLOAT, {.COLOR}, {.SAMPLED, .STORAGE, .TRANSFER_SRC, .TRANSFER_DST}, 2, 0) or_return
	defer img_destroy(ctx, &mip_img)
	mip_out := img_create(ctx, MW1, MH1, .R16G16B16A16_SFLOAT, {.COLOR}, {.STORAGE, .TRANSFER_SRC}, 1, 0) or_return
	defer img_destroy(ctx, &mip_out)

	vci0 := vk.ImageViewCreateInfo {
		sType            = .IMAGE_VIEW_CREATE_INFO,
		image            = mip_img.image,
		viewType         = .D2,
		format           = .R16G16B16A16_SFLOAT,
		subresourceRange = {aspectMask = {.COLOR}, baseMipLevel = 0, levelCount = 1, layerCount = 1},
	}
	mip0_view: vk.ImageView
	vk_must(vk.CreateImageView(ctx.device, &vci0, nil, &mip0_view), "CreateImageView mip0") or_return
	defer vk.DestroyImageView(ctx.device, mip0_view, nil)

	vci1 := vk.ImageViewCreateInfo {
		sType            = .IMAGE_VIEW_CREATE_INFO,
		image            = mip_img.image,
		viewType         = .D2,
		format           = .R16G16B16A16_SFLOAT,
		subresourceRange = {aspectMask = {.COLOR}, baseMipLevel = 1, levelCount = 1, layerCount = 1},
	}
	mip1_view: vk.ImageView
	vk_must(vk.CreateImageView(ctx.device, &vci1, nil, &mip1_view), "CreateImageView mip1") or_return
	defer vk.DestroyImageView(ctx.device, mip1_view, nil)

	mip0_data := make([][4]f16, MW * MH)
	defer delete(mip0_data)
	for y in 0 ..< MH {
		for x in 0 ..< MW {
			mip0_data[y * MW + x] = {f16(x), f16(y * 2), f16(0.5 * f32((x + y) & 3)), f16(1.0)}
		}
	}
	upload_img_data(ctx, &mip_img, slice.to_bytes(mip0_data), 0) or_return

	S0, S1, S2 :: 8, 9, 10
	mip0_wrap := Vk_Img{view = mip0_view}
	mip1_wrap := Vk_Img{view = mip1_view}
	set_sampled_slot(ctx, S0, &mip0_wrap)
	defer clear_sampled_slot(ctx, S0)
	set_sampled_slot(ctx, S1, &mip1_wrap)
	defer clear_sampled_slot(ctx, S1)
	set_storage_slot(ctx, S1, &mip1_wrap)
	set_storage_slot(ctx, S2, &mip_out)

	Mip_Push :: struct {
		src_tex, dst_mip: u32,
	}
	mp := Mip_Push{src_tex = S0, dst_mip = S1}
	mp_bytes := slice.bytes_from_ptr(&mp, size_of(mp))
	rp := Mip_Push{src_tex = S1, dst_mip = S2}
	rp_bytes := slice.bytes_from_ptr(&rp, size_of(rp))

	record_begin(ctx) or_return
	barrier_img_init(ctx.cmd, &mip_out)
	vk.CmdBindPipeline(ctx.cmd, .COMPUTE, mpipe)
	push_bytes_cmd(ctx, mp_bytes)
	vk.CmdDispatch(ctx.cmd, 1, 1, 1)
	barrier_all(ctx.cmd)
	vk.CmdBindPipeline(ctx.cmd, .COMPUTE, rpipe)
	push_bytes_cmd(ctx, rp_bytes)
	vk.CmdDispatch(ctx.cmd, 1, 1, 1)
	barrier_all(ctx.cmd)
	submit_wait(ctx) or_return

	gpu_mip1 := make([][4]f16, MW1 * MH1)
	defer delete(gpu_mip1)
	readback_img(ctx, &mip_img, slice.to_bytes(gpu_mip1), 1) or_return
	gpu_mip_out := make([][4]f16, MW1 * MH1)
	defer delete(gpu_mip_out)
	readback_img(ctx, &mip_out, slice.to_bytes(gpu_mip_out), 0) or_return

	cpu_mip1 := make([][4]f16, MW1 * MH1)
	defer delete(cpu_mip1)
	cpu_mip_out := make([][4]f16, MW1 * MH1)
	defer delete(cpu_mip_out)
	cpu_textures := [11]oksl.Channel_Image{}
	cpu_textures[S0] = {format = .Rgba16f, pixels = slice.to_bytes(mip0_data), width = MW, height = MH, stride = MW * 8}
	cpu_textures[S1] = {format = .Rgba16f, pixels = slice.to_bytes(cpu_mip1), width = MW1, height = MH1, stride = MW1 * 8}
	cpu_images := [11]oksl.Storage_Image{}
	cpu_images[S1] = {data = slice.to_bytes(cpu_mip1), width = MW1, height = MH1, format = .Rgba16f}
	cpu_images[S2] = {data = slice.to_bytes(cpu_mip_out), width = MW1, height = MH1, format = .Rgba16f}

	oksl.run_compute(&mm.program, mp_bytes, {1, 1, 1}, &scratch, {textures = cpu_textures[:], images = cpu_images[:]})
	oksl.run_compute(&rm.program, rp_bytes, {1, 1, 1}, &scratch, {textures = cpu_textures[:], images = cpu_images[:]})

	max_mip_diff := f32(0)
	for i in 0 ..< len(cpu_mip1) {
		for ch in 0 ..< 4 {
			max_mip_diff = max(max_mip_diff, math.abs(f32(gpu_mip1[i][ch]) - f32(cpu_mip1[i][ch])))
			max_mip_diff = max(max_mip_diff, math.abs(f32(gpu_mip_out[i][ch]) - f32(cpu_mip_out[i][ch])))
		}
	}

	// Fourth check: dual-format (rgba8 + rgba16f) binding-1 alias shader with the same handle in both fields.
	dual_src := `#version 310 es
layout(local_size_x = 4, local_size_y = 4, local_size_z = 1) in;
push Dual_Fmt {
	layout(rgba8) writeonly image2D dst8;
	layout(rgba16f) writeonly image2D dst16;
	uint mode;
} d;
void main() {
	ivec2 p = ivec2(gl_GlobalInvocationID.xy);
	ivec2 sz = d.mode == 0u ? imageSize(d.dst8) : imageSize(d.dst16);
	if (p.x >= sz.x || p.y >= sz.y) {
		return;
	}
	if (d.mode == 0u) {
		imageStore(d.dst8, p, vec4(float(p.x) * 0.25, float(p.y) * 0.25, 0.5, 1.0));
	} else {
		imageStore(d.dst16, p, vec4(-2.0 + float(p.x) * 0.5, 4.5 - float(p.y) * 0.25, 0.25, 1.0));
	}
}`
	dm, derrs, dok := oksl.compile(dual_src, {profile = .Glsl, stage = .Compute, layout = .Oplat})
	defer oksl.destroy(dm)
	if !dok {
		fmt.eprint(oksl.format_errors(derrs))
		return false
	}
	dpipe := create_comp_pipe(ctx, dm.spirv) or_return
	defer vk.DestroyPipeline(ctx.device, dpipe, nil)

	DW, DH :: 4, 4
	d8_img := img_create(ctx, DW, DH, .R8G8B8A8_UNORM, {.COLOR}, {.STORAGE, .TRANSFER_SRC}) or_return
	defer img_destroy(ctx, &d8_img)
	d16_img := img_create(ctx, DW, DH, .R16G16B16A16_SFLOAT, {.COLOR}, {.STORAGE, .TRANSFER_SRC}) or_return
	defer img_destroy(ctx, &d16_img)
	set_storage_slot(ctx, 11, &d8_img)
	set_storage_slot(ctx, 12, &d16_img)

	Dual_Push :: struct {
		dst8, dst16, mode: u32,
	}
	dp0 := Dual_Push{dst8 = 11, dst16 = 11, mode = 0}
	dp1 := Dual_Push{dst8 = 12, dst16 = 12, mode = 1}
	dp0_bytes := slice.bytes_from_ptr(&dp0, size_of(dp0))
	dp1_bytes := slice.bytes_from_ptr(&dp1, size_of(dp1))

	record_begin(ctx) or_return
	barrier_img_init(ctx.cmd, &d8_img)
	barrier_img_init(ctx.cmd, &d16_img)
	vk.CmdBindPipeline(ctx.cmd, .COMPUTE, dpipe)
	push_bytes_cmd(ctx, dp0_bytes)
	vk.CmdDispatch(ctx.cmd, 1, 1, 1)
	push_bytes_cmd(ctx, dp1_bytes)
	vk.CmdDispatch(ctx.cmd, 1, 1, 1)
	barrier_all(ctx.cmd)
	submit_wait(ctx) or_return

	gpu_d8 := make([]u8, DW * DH * 4)
	defer delete(gpu_d8)
	gpu_d16 := make([][4]f16, DW * DH)
	defer delete(gpu_d16)
	readback_img(ctx, &d8_img, gpu_d8) or_return
	readback_img(ctx, &d16_img, slice.to_bytes(gpu_d16)) or_return

	cpu_d8 := make([]u8, DW * DH * 4)
	defer delete(cpu_d8)
	cpu_d16 := make([][4]f16, DW * DH)
	defer delete(cpu_d16)
	d_imgs := [13]oksl.Storage_Image{}
	d_imgs[11] = {data = cpu_d8, width = DW, height = DH, format = .Rgba8}
	d_imgs[12] = {data = slice.to_bytes(cpu_d16), width = DW, height = DH, format = .Rgba16f}
	oksl.run_compute(&dm.program, dp0_bytes, {1, 1, 1}, &scratch, {images = d_imgs[:]})
	oksl.run_compute(&dm.program, dp1_bytes, {1, 1, 1}, &scratch, {images = d_imgs[:]})

	dual_u8 := 0
	for i in 0 ..< len(cpu_d8) {
		dual_u8 = max(dual_u8, abs(int(gpu_d8[i]) - int(cpu_d8[i])))
	}
	dual_f16 := f32(0)
	for i in 0 ..< len(cpu_d16) {
		for ch in 0 ..< 4 {
			dual_f16 = max(dual_f16, math.abs(f32(gpu_d16[i][ch]) - f32(cpu_d16[i][ch])))
		}
	}

	fmt.printfln("[%s] compute storage_rgba16f parity: f16=%.6f (==0), mip=%.6f (==0), dual_u8=%d (<=1), dual_f16=%.6f (==0), meta_exact=%v",
		ctx.device_name, max_f16, max_mip_diff, dual_u8, dual_f16, meta_ok)
	return max_f16 == 0 && max_mip_diff == 0 && dual_u8 <= 1 && dual_f16 == 0 && meta_ok
}

main :: proc() {
	icd := ""
	device_filter := ""
	for i := 1; i < len(os.args); i += 1 {
		switch os.args[i] {
		case "-icd":
			if i + 1 < len(os.args) {
				i += 1
				icd = os.args[i]
			}
		case "-device":
			if i + 1 < len(os.args) {
				i += 1
				device_filter = os.args[i]
			}
		}
	}
	if icd != "" {
		_ = os.set_env("VK_DRIVER_FILES", icd)
	}

	ctx: Vk_Ctx
	if !ctx_init(&ctx, device_filter) {
		os.exit(1)
	}
	defer ctx_destroy(&ctx)

	ok := true
	ok = check_triangle(&ctx) && ok
	ok = check_all_types(&ctx) && ok
	ok = check_discard_terminate(&ctx) && ok
	ok = check_indexed_depth(&ctx) && ok
	ok = check_fixed_rule(&ctx) && ok
	ok = check_fixed_rule_bool_and_matrices(&ctx) && ok
	ok = check_textured_quad(&ctx) && ok
	ok = check_texture_array(&ctx) && ok
	ok = check_shadertoy_tex(&ctx) && ok
	ok = check_fixed_rule_glsl(&ctx) && ok
	ok = check_fixed_rule_sksl(&ctx) && ok
	ok = check_compute_storage_and_hist(&ctx) && ok
	ok = check_compute_nv12(&ctx) && ok
	ok = check_pointee_matrices(&ctx) && ok
	ok = check_pointee_handles(&ctx) && ok
	ok = check_pointee_handle_arrays(&ctx) && ok
	ok = check_ptr_neg_index(&ctx) && ok
	ok = check_inlined_pointee_handle(&ctx) && ok
	ok = check_compute_storage_rgba16f(&ctx) && ok
	if !ok {
		os.exit(1)
	}
	if ctx.validation_errors > 0 {
		fmt.eprintfln("vk_push: %d Vulkan validation error(s) on %s", ctx.validation_errors, ctx.device_name)
		os.exit(1)
	}
	fmt.printfln("[%s] vk_push: all checks passed", ctx.device_name)
}
