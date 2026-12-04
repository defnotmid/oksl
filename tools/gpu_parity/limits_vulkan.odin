#+build linux, windows
package gpu_parity

import gpu "oplat:gpu"
import vk "vendor:vulkan"

query_sampling_limits :: proc(dev: ^gpu.Device) -> Sampling_Limits {
	props: vk.PhysicalDeviceProperties
	vk.GetPhysicalDeviceProperties(dev.physical, &props)
	return {
		sub_texel_bits = props.limits.subTexelPrecisionBits,
		mipmap_bits    = props.limits.mipmapPrecisionBits,
	}
}
