// Renders a shader with the CPU interpreter to a PNG.
//
//     odin run tools/cpu_render -- shader.sksl|.glsl|.frag out.png [width height time]
//
// The extension says what the source is (oksl.SOURCE_EXTENSIONS): `.glsl`
// Shadertoy code, `.frag` a GLSL ES 3.0 fragment shader (its location 0
// input gets the layer's uv), otherwise SkSL.
package cpu_render

import "core:c"
import "core:fmt"
import "core:os"
import "core:slice"
import "core:strconv"
import "core:strings"
import "core:time"
import oksl "../.."
import stbi "vendor:stb/image"

// A 64x64 colour checker for the channels, sampled bilinear with repeat.
TEX :: 64

make_checker_channel :: proc(allocator := context.allocator) -> oksl.Channel_Image {
	px := make([]u8, TEX * TEX * 4, allocator)
	for y in 0 ..< TEX {
		for x in 0 ..< TEX {
			on := ((x / 8) + (y / 8)) % 2 == 0
			off := (y * TEX + x) * 4
			px[off + 0] = u8(f32(x) / TEX * 255 + 0.5)
			px[off + 1] = u8(f32(y) / TEX * 255 + 0.5)
			px[off + 2] = u8((f32(0.9) if on else f32(0.2)) * 255 + 0.5)
			px[off + 3] = 255
		}
	}
	return oksl.Channel_Image{
		format = .Rgba8,
		pixels = px,
		width  = TEX,
		height = TEX,
		wrap   = {.Repeat, .Repeat},
		filter = .Linear,
	}
}

main :: proc() {
	if len(os.args) < 3 {
		fmt.eprintln("usage: cpu_render shader.sksl|shader.glsl out.png [width height time]")
		os.exit(1)
	}
	w, h := 256, 144
	t: f32 = 1.5
	if len(os.args) > 5 {
		w = strconv.parse_int(os.args[3]) or_else w
		h = strconv.parse_int(os.args[4]) or_else h
		t = f32(strconv.parse_f64(os.args[5]) or_else 1.5)
	}
	data, err := os.read_entire_file(os.args[1], context.allocator)
	if err != nil {
		fmt.eprintln("can not read", os.args[1])
		os.exit(1)
	}
	m: ^oksl.Module
	errors: []oksl.Error
	ok: bool
	options, _ := oksl.options_of_path(os.args[1])
	m, errors, ok = oksl.compile(string(data), options)
	defer oksl.destroy(m)
	if !ok {
		fmt.eprint(oksl.format_errors(errors, context.temp_allocator))
		os.exit(1)
	}
	block := slice.to_bytes(make([]u32, (m.block_size + 3) / 4))[:m.block_size]
	oksl.write_builtins(block, {resolution = {f32(w), f32(h), 1}, time = t, frame = 90, frame_rate = 60, channel_resolution = {{TEX, TEX, 1}, {TEX, TEX, 1}, {TEX, TEX, 1}, {TEX, TEX, 1}}})
	oksl.set_uniform(m, block, "uSpeed", {0.5})
	oksl.set_uniform(m, block, "uScale", {1.5})
	oksl.set_uniform(m, block, "uTint", {1, 0.9, 0.8})
	oksl.set_uniform(m, block, "uPalette", {1, 0.2, 0.2, 1}, 0)
	oksl.set_uniform(m, block, "uPalette", {0.2, 1, 0.2, 1}, 1)
	oksl.set_uniform(m, block, "uPalette", {0.2, 0.2, 1, 1}, 2)
	oksl.set_uniform(m, block, "uRot", {0.8, 0.6, -0.6, 0.8})
	oksl.set_uniform(m, block, "uMode", {1})
	oksl.set_uniform(m, block, "uInvert", {0})
	pixels := make([]u8, w * h * 4)
	for i in 0 ..< w * h {
		pixels[i * 4 + 3] = 255
	}
	scratch: oksl.Scratch
	defer oksl.scratch_destroy(&scratch)
	start := time.tick_now()
	checker := make_checker_channel(context.temp_allocator)
	chans := [oksl.SAMPLER_COUNT]oksl.Channel_Image{0 ..< oksl.SAMPLER_COUNT = checker}
	fp: oksl.Fixed_Push
	push, run_opts := oksl.fixed_push(&fp, m, block, chans[:])
	oksl.run(&m.program, push, w, h, pixels, w * 4, &scratch, run_opts)
	fmt.printfln("%s: %d instructions, %d slots, %.1f ms", os.args[1], len(m.program.code), m.program.num_slots, time.duration_milliseconds(time.tick_since(start)))
	stbi.write_png(strings.clone_to_cstring(os.args[2]), i32(w), i32(h), 4, raw_data(pixels), c.ptrdiff_t(w * 4))
}
