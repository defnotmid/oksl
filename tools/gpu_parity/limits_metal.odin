#+build darwin
package gpu_parity

import gpu "oplat:gpu"

// Metal Shading Language (MSL 3.x) and MTLDevice do not specify or expose
// sub-texel or mipmap precision bit-count limits; Metal tolerances in
// sampling_tolerance() stay paired with parity.metal_lod.
query_sampling_limits :: proc(_: ^gpu.Device) -> Sampling_Limits {
	return {sub_texel_bits = 8, mipmap_bits = 6}
}
