// oksl compiles shaders to SPIR-V, MSL and DXBC for SDL_GPU, and to a program the
// CPU interpreter runs, with no external compiler. One front end (lexer,
// preprocessor, parser, checker) takes three kinds of source: SkSL (Skia
// runtime effects, `half4 main(float2 coord)`), Shadertoy's GLSL ES 3
// (`mainImage`, through `compile_shadertoy`) and GLSL ES 3.0 fragment
// shaders (`void main()` with in and out variables, `compile_glsl`). See
// README.md.
package oksl

import "core:fmt"
import "core:mem/virtual"
import "core:strings"

Layout :: enum u8 {
	Sdl_Gpu,
	Oplat,
}

Options :: struct {
	// The kind of source (dialect.odin): Skia's SkSL effects, Shadertoy's
	// GLSL or a GLSL ES 3.0 fragment shader.
	profile:  Profile,
	// The pipeline stage (the profile's PROFILE_RULES stages).
	stage:    Stage,
	// Target ABI/layout (.Sdl_Gpu by default, or .Oplat for Vulkan 1.3 / Metal 3).
	layout:   Layout,
	// Source preprocessed and checked ahead of the shader's own, whose
	// macros apply to it: a host's built-in declarations and #defines.
	// Its errors are the Prelude's; uniforms and inputs it declares that
	// the shader never uses are left out (GLSL profile).
	prelude:  string,
	// Shadertoy: return mainImage's colour as it is (unclamped, with its
	// alpha) rather than clamped and opaque, for a pass that renders into a
	// float target another pass reads (compile_program's buffers).
	unclamped: bool,
	// Skip outputs the host does not need.
	no_spirv: bool,
	no_msl:   bool,
	no_cpu:   bool,
	// Also emit DXBC (Module.dxbc) for Direct3D 12; what D3D12 lacks is an
	// error (gl_NumWorkGroups without num_work_groups_uniform:
	// Dxbc_Num_Work_Groups; local_size_z over 64: Dxbc_Local_Size_Z; more
	// than 64 UAVs or 128 SRVs: Dxbc_Too_Many_Uavs, Dxbc_Too_Many_Srvs).
	dxbc:     bool,
	// Compute: gl_NumWorkGroups is a uvec3 the checker adds to the uniform
	// block, read by SPIR-V, MSL and DXBC, for hosts that dispatch through
	// APIs without a group count (Direct3D 12 has no system value for it and
	// SDL_GPU passes none): write the dispatch's group count as three u32s
	// at Module.num_work_groups_offset. The CPU reads run_compute's
	// `groups`, which it knows, whatever the block holds.
	num_work_groups_uniform: bool,
	// Vertex shaders: runs of main for other environments, each giving the
	// vertex's position there (a motion blur's shutter opening). In
	// compile_pipeline, the vertex stage's.
	taps:     []Tap,
}

// One more run of what a vertex shader's main does toward gl_Position,
// before main itself, as a copy of the statements the position depends on
// (in main, the functions it reaches and the globals' initializers): in tap
// N each uniform reads at its offset plus (N + 1) * `Module.block_stride`,
// the attributes listed read their twins, gl_Position goes to `position`,
// and the shader's own outputs and globals are private to the copy.
Tap :: struct {
	// An `out vec4` (declared in the prelude) the run's gl_Position goes to.
	position:   string,
	// Attributes the run reads from twins, `in` variables of the same type:
	// {"position", "o3dOpenPosition"}. A twin the copy never reads is no
	// input.
	attributes: [][2]string,
}

// A user uniform in the block (after the built-ins at OFFSET_USER).
Uniform_Info :: struct {
	name:   string,
	type:   Type,
	// Byte offset in the uniform block, std140.
	offset: int,
	// Bytes the uniform occupies (arrays: count * stride).
	size:   int,
	// Array element count, 0 for non-arrays.
	count:  int,
	// Byte stride between array elements (16 under std140).
	stride: int,
}

// A stage input or output: what the vertex shader writes at `location`,
// or the colour target `location`. The layer profiles have one of each
// (uv and the colour, at 0).
Stage_Var_Info :: struct {
	name:     string,
	type:     Type,
	location: int,
	// Inputs: not interpolated.
	flat:     bool,
	// Varyings (vertex outputs, fragment inputs): the float offset in the
	// CPU interpreter's record of `Module.varying_floats` per vertex
	// (run_vertex writes it, run_fragment reads it, interpolated; integer
	// varyings are flat and travel as their bits).
	offset:   int,
}

// Storage images a compute shader may declare.
IMAGE_COUNT :: 16

// A storage buffer: element i of `element` (std430) at byte i * stride.
Storage_Buffer_Info :: struct {
	// The block's name (`buffer Name { ... }`).
	name:      string,
	element:   Type,
	stride:    int,
	readonly:  bool,
	writeonly: bool,
}

// A struct member's reflection (std430 byte offset when `std430` applies).
Struct_Field_Info :: struct {
	name:   string,
	type:   Type,
	offset: int,
}

// A declared struct (`Type.strukt` into `Module.structs`).
Buffer_Struct_Info :: struct {
	name:   string,
	size:   int,
	align:  int,
	fields: []Struct_Field_Info,
}

Push_Field_Kind :: enum u8 {
	Value,
	Pointer,
	Texture,
	Sampler,
	Image,
}

Push_Field_Info :: struct {
	name:      string,
	kind:      Push_Field_Kind,
	type:      Type,
	offset:    int,
	size:      int,
	format:    Image_Format,
	readonly:  bool,
	writeonly: bool,
}

Push_Info :: struct {
	name:   string,
	size:   int,
	align:  int,
	fields: []Push_Field_Info,
}

// A 2D storage image (`uniform layout(<format>) image2D/uimage2D/iimage2D`).
Storage_Image_Info :: struct {
	name:      string,
	format:    Image_Format,
	readonly:  bool,
	writeonly: bool,
}

Module :: struct {
	// SPIR-V 1.0 fragment module; entry point "main".
	spirv:         []u32,
	// Metal source; entry point MSL_ENTRY.
	msl:           string,
	// A DXBC container (Shader Model 5.1: vs_5_1, ps_5_1 or cs_5_1) for Direct3D
	// 12, when Options.dxbc asks for it; entry point DXBC_ENTRY.
	dxbc:          []u8,
	// The uniforms of the block's first environment (the shader's own;
	// not Options.num_work_groups_uniform's).
	uniforms:      []Uniform_Info,
	// Options.num_work_groups_uniform: the byte offset in the block of the
	// uvec3 a GPU reads gl_NumWorkGroups from (write the dispatch's group
	// count there as three u32s); -1 when the shader does not read it or
	// the option is off.
	num_work_groups_offset: int,
	// Size of the uniform block in bytes (a multiple of 16): (1 + taps)
	// environments of `block_stride` bytes, each laid out as `uniforms`.
	block_size:    int,
	block_stride:  int,
	taps:          int,
	// The inputs (INPUTS rows) the shader reads.
	inputs_used:   Inputs,
	// Channels the shader samples; bind at least `num_samplers` samplers.
	channels_used: bit_set[0 ..< SAMPLER_COUNT],
	// The channels that are sampler2DArrays: bind 2D array textures.
	channel_arrays: bit_set[0 ..< SAMPLER_COUNT],
	num_samplers:  int,
	// The name each channel binds by: a `uniform shader` child, "iChannelN"
	// or a `uniform sampler2D` ("" when unused).
	channel_names: [SAMPLER_COUNT]string,
	// Where the source first names each channel (for diagnostics).
	channel_pos:   [SAMPLER_COUNT]Pos,
	// 1 with a uniform block, else 0: SDL_GPU's num_uniform_buffers, which
	// Metal's storage buffer indices follow.
	num_uniform_buffers:            int,
	// SDL_GPU resource counts for graphics and compute pipelines.
	num_readonly_storage_textures:  int,
	num_readonly_storage_buffers:   int,
	num_readwrite_storage_textures: int,
	num_readwrite_storage_buffers:  int,
	// Storage buffers in SDL_GPU binding order (readonly first, then
	// read-write / writeonly, each in declaration order; Run_Options.buffers
	// on the CPU).
	storage_buffers: []Storage_Buffer_Info,
	// Storage images in SDL_GPU binding order (readonly first, then
	// read-write / writeonly, each in declaration order; Run_Options.images
	// on the CPU).
	storage_images:  []Storage_Image_Info,
	// Declared structs (`Type.strukt`) when the module binds storage buffers.
	structs:         []Buffer_Struct_Info,
	// Compute workgroup dimensions (`layout(local_size_*) in;`); zero for
	// graphics stages.
	threadcount:     [3]u32,
	profile:         Profile,
	stage:           Stage,
	layout:          Layout,
	// Push block reflection under Layout.Oplat (zero when absent).
	push:            Push_Info,
	// Floats per vertex in the varyings' record (Stage_Var_Info.offset).
	varying_floats: int,
	stage_inputs:  []Stage_Var_Info,
	stage_outputs: []Stage_Var_Info,
	program:       Program,
	arena:         virtual.Arena,
}

SPIRV_ENTRY :: "main"
MSL_ENTRY :: "oksl_main"
DXBC_ENTRY :: "main"

// Compiles `source` as `options.profile` (SkSL by default). On failure
// `errors` lists every problem found (with line:column) and the module is
// empty. `errors` and the module live until `destroy`.
compile :: proc(source: string, options := Options{}) -> (m: ^Module, errors: []Error, ok: bool) {
	m = module_new() or_return
	context.allocator = virtual.arena_allocator(&m.arena)
	u, toks, front_ok := module_front(source, options, .Main, .Prelude)
	if !front_ok {
		return m, u.errors[:], false
	}
	ok = module_build(m, u, toks, options)
	return m, u.errors[:], ok
}

// A unit for `options` and the preprocessed tokens of its prelude and
// source (positioned in sources `src` and `prelude_src`), in the context's
// allocator (the module's arena: names in the module point into the
// sources).
@(private)
module_front :: proc(source: string, options: Options, src, prelude_src: Source) -> (u: ^Unit, toks: []Token, ok: bool) {
	u = new(Unit)
	unit_init(u, options.profile, context.allocator, buffer_pass = options.unclamped, stage = options.stage, taps = options.taps, num_groups_uniform = options.num_work_groups_uniform, layout = options.layout)
	if options.stage not_in PROFILE_RULES[options.profile].stages {
		append(&u.errors, Error{pos = {line = 1, col = 1, src = src}, code = .Stage_Unsupported, a = PROFILE_NAMES[options.profile], b = STAGE_NAMES[options.stage]})
		return u, nil, false
	}
	if options.dxbc && options.layout == .Oplat {
		append(&u.errors, Error{pos = {line = 1, col = 1, src = src}, code = .Oplat_Dxbc})
		return u, nil, false
	}
	if len(options.taps) > 0 && options.stage != .Vertex {
		append(&u.errors, Error{pos = {line = 1, col = 1, src = src}, code = .Tap_Stage, a = STAGE_NAMES[options.stage]})
		return u, nil, false
	}
	if len(options.taps) > 0 && options.layout == .Oplat {
		append(&u.errors, Error{pos = {line = 1, col = 1, src = src}, code = .Oplat_Taps})
		return u, nil, false
	}
	if options.num_work_groups_uniform && options.layout == .Oplat {
		append(&u.errors, Error{pos = {line = 1, col = 1, src = src}, code = .Oplat_Num_Work_Groups})
		return u, nil, false
	}
	pp: Preprocessor
	preprocess_init(&pp, options.profile, &u.errors, context.allocator)
	defer preprocess_destroy(&pp)
	if options.prelude != "" {
		preprocess_unit(&pp, tokenize_source(strings.clone(options.prelude), prelude_src))
	}
	main_toks := tokenize_source(strings.clone(source), src)
	preprocess_unit(&pp, main_toks)
	toks = preprocess_end(&pp, main_toks[len(main_toks) - 1].pos)
	return u, toks, tokens_valid(toks, &u.errors)
}

@(private)
module_new :: proc(allocator := context.allocator) -> (m: ^Module, ok: bool) {
	m = new(Module, allocator)
	if virtual.arena_init_growing(&m.arena) != nil {
		free(m)
		return nil, false
	}
	return m, true
}

// Tokens of `src`, positioned in source `which`.
@(private)
tokenize_source :: proc(src: string, which: Source) -> []Token {
	toks := tokenize(src)
	for &t in toks {
		t.pos.src = which
	}
	return toks[:]
}

// Reports malformed tokens; false if there were errors already or now.
@(private)
tokens_valid :: proc(toks: []Token, errors: ^[dynamic]Error) -> bool {
	for t in toks {
		if t.kind == .Invalid {
			append(errors, Error{pos = t.pos, code = .Unexpected_Character, a = t.text})
		}
	}
	return len(errors) == 0
}

// Parses preprocessed tokens into `u` (which may hold syntax already),
// checks it and fills `m` with its reflection and code.
@(private)
module_build :: proc(m: ^Module, u: ^Unit, toks: []Token, options: Options) -> bool {
	checked := module_check(u, toks) or_return
	if options.dxbc && !dxbc_supported(u, &checked) {
		return false
	}
	module_emit(m, u, &checked, options)
	return true
}

// Parses and checks a unit.
@(private)
module_check :: proc(u: ^Unit, toks: []Token) -> (checked: Checked, ok: bool) {
	context.allocator = u.allocator
	parse(u, toks)
	if len(u.errors) > 0 {
		return {}, false
	}
	return check(u)
}

// Fills a module from a checked unit: reflection and every output.
@(private)
module_emit :: proc(m: ^Module, u: ^Unit, c: ^Checked, options: Options) {
	context.allocator = u.allocator

	m.block_size = c.block_size
	m.block_stride = c.block_stride
	m.taps = c.taps
	m.inputs_used = c.inputs_used
	// The taps' copies follow the first environment's uniforms.
	uniforms := make([dynamic]Uniform_Info)
	m.num_work_groups_offset = -1
	if c.num_groups_uniform != 0 {
		m.num_work_groups_offset = u.syms[c.num_groups_uniform].index
	}
	for sid in c.uniforms {
		s := u.syms[sid]
		if s.index >= c.block_stride {
			break
		}
		if sid == c.num_groups_uniform {
			// Not the shader's: it has its own field.
			continue
		}
		t := ty(u, s.type)
		size := 0
		if u.layout == .Oplat {
			size, _, _ = odin_layout(u, t)
		} else {
			_, size = std140(t)
		}
		info := Uniform_Info{name = s.name, type = t, offset = s.index, size = size}
		if t.array > 0 {
			info.count = int(t.array)
			info.stride = odin_array_stride(u, t) if u.layout == .Oplat else std140_array_stride(t)
		}
		append(&uniforms, info)
	}
	m.uniforms = uniforms[:]
	for ch, i in c.channels {
		if ch == 0 {
			continue
		}
		m.channels_used += {i}
		if sym_type(u, ch) == T_SAMPLER_ARRAY {
			m.channel_arrays += {i}
		}
		m.num_samplers = i + 1
		m.channel_names[i] = strings.clone(u.syms[ch].name)
		// Where the source first names the channel.
		m.channel_pos[i] = u.syms[ch].pos
		for e in u.exprs {
			if e.kind == .Ident && e.sym == ch {
				m.channel_pos[i] = e.pos
				break
			}
		}
	}
	buffers := make([]Storage_Buffer_Info, len(c.buffers))
	for b, i in c.buffers {
		t := sym_type(u, b)
		stride := std430_stride(u, t)
		bd := u.buffer_decls[c.buffer_decls[i]]
		buffers[i] = {strings.clone(bd.block), t, stride, bd.readonly, bd.writeonly}
	}
	m.storage_buffers = buffers
	if c.push.present {
		fields := make([]Push_Field_Info, len(c.push.fields))
		for sid, i in c.push.fields {
			sym := u.syms[sid]
			t := ty(u, sym.type)
			kind := Push_Field_Kind.Value
			fsize := 0
			fmt_q := Image_Format.None
			ro, wo := false, false
			#partial switch sym.storage {
			case .Push_Ptr:
				kind = .Pointer
				fsize = GPU_PTR_SIZE
				ro = sym.readonly
				wo = sym.writeonly
			case .Push_Texture:
				kind = .Texture
				fsize = HANDLE_SIZE
			case .Push_Sampler:
				kind = .Sampler
				fsize = HANDLE_SIZE
			case .Push_Image:
				kind = .Image
				fsize = HANDLE_SIZE
				fmt_q = image_format_of(t)
				ro = image_readonly(t)
				wo = image_writeonly(t)
			case:
				fsize, _, _ = odin_layout(u, t)
			}
			fields[i] = {
				name      = strings.clone(sym.name),
				kind      = kind,
				type      = t,
				offset    = sym.index,
				size      = fsize,
				format    = fmt_q,
				readonly  = ro,
				writeonly = wo,
			}
		}
		m.push = {
			name   = strings.clone(c.push.name),
			size   = c.push.size,
			align  = c.push.align,
			fields = fields,
		}
		if !c.push.fixed_rule {
			m.block_size = c.push.size
		}
		if len(u.structs) > 0 {
			structs := make([]Buffer_Struct_Info, len(u.structs))
			for sd, st_idx in u.structs {
				sf := struct_fields(u, i32(st_idx))
				sfields := make([]Struct_Field_Info, len(sf))
				sz, al, sok := odin_layout(u, Type{base = .Struct, strukt = i32(st_idx)})
				for f, fi in sf {
					off := odin_field_offset(u, i32(st_idx), i32(fi)) if sok else 0
					sfields[fi] = {strings.clone(f.name), ty(u, f.type), off}
				}
				structs[st_idx] = {strings.clone(sd.name), sz if sok else 0, al if sok else 0, sfields}
			}
			m.structs = structs
		}
	} else if len(c.buffers) > 0 && len(u.structs) > 0 {
		structs := make([]Buffer_Struct_Info, len(u.structs))
		for sd, st_idx in u.structs {
			sf := struct_fields(u, i32(st_idx))
			fields := make([]Struct_Field_Info, len(sf))
			sz, al, sok := std430(u, Type{base = .Struct, strukt = i32(st_idx)})
			for f, fi in sf {
				fields[fi] = {strings.clone(f.name), ty(u, f.type), std430_field_offset(u, i32(st_idx), i32(fi))}
			}
			structs[st_idx] = {strings.clone(sd.name), sz if sok else 0, al if sok else 0, fields}
		}
		m.structs = structs
	}
	images := make([]Storage_Image_Info, len(c.images))
	for im, i in c.images {
		t := sym_type(u, im)
		images[i] = {strings.clone(u.syms[im].name), image_format_of(t), image_readonly(t), image_writeonly(t)}
	}
	m.storage_images = images
	m.num_readonly_storage_buffers = c.num_ro_buffers
	m.num_readwrite_storage_buffers = len(c.buffers) - c.num_ro_buffers
	m.num_readonly_storage_textures = c.num_ro_images
	m.num_readwrite_storage_textures = len(c.images) - c.num_ro_images
	if u.stage == .Compute {
		m.threadcount = c.local_size
	}
	inputs := make([dynamic]Stage_Var_Info)
	outputs := make([dynamic]Stage_Var_Info)
	for row in c.interface {
		m.num_uniform_buffers += 1 if row.kind == .Uniform_Block else 0
		if row.kind == .Stage_In || row.kind == .Stage_Out {
			s := u.syms[row.sym]
			info := Stage_Var_Info{strings.clone(s.name), ty(u, s.type), int(row.binding), row.flat, int(row.offset)}
			append(&inputs if row.kind == .Stage_In else &outputs, info)
		}
	}
	m.stage_inputs = inputs[:]
	m.stage_outputs = outputs[:]
	if !options.no_cpu {
		m.program = build_program(u, c)
		if u.stage == .Fragment {
			kept := 0
			for in_ in m.stage_inputs {
				for pv in m.program.inputs {
					if pv.kind == .Stage_In && int(pv.location) == in_.location {
						m.stage_inputs[kept] = in_
						kept += 1
						break
					}
				}
			}
			m.stage_inputs = m.stage_inputs[:kept]
		}
	}
	if u.layout == .Oplat && (!options.no_spirv || !options.no_msl) {
		inline_oplat_ptr_helpers(u, c)
	}
	if !options.no_spirv {
		m.spirv = emit_spirv(u, c)
	}
	if !options.no_msl {
		m.msl = emit_msl(u, c)
	}
	if options.dxbc {
		m.dxbc = emit_dxbc(u, c)
	}
	m.profile = u.profile
	m.stage = u.stage
	m.layout = u.layout
	m.varying_floats = c.varying_floats
}

// Emits Odin `#assert(size_of(...))`, `#assert(align_of(...))`, and
// `#assert(offset_of(...))` checks for the module's push block and every
// struct it uses.
format_odin_asserts :: proc(m: ^Module, allocator := context.allocator) -> string {
	if m == nil || m.push.name == "" {
		return ""
	}
	b := strings.builder_make(allocator)
	seen := make([]bool, len(m.structs), context.temp_allocator)
	collect :: proc(m: ^Module, t: Type, seen: []bool) {
		if t.array > 0 {
			collect(m, elem_type(t), seen)
			return
		}
		if t.base == .Struct && t.strukt >= 0 && int(t.strukt) < len(m.structs) {
			if seen[t.strukt] {
				return
			}
			seen[t.strukt] = true
			for f in m.structs[t.strukt].fields {
				collect(m, f.type, seen)
			}
		}
	}
	for f in m.push.fields {
		collect(m, f.type, seen)
	}
	for st, idx in m.structs {
		if !seen[idx] || len(st.fields) == 0 {
			continue
		}
		fmt.sbprintf(&b, "#assert(size_of(%s) == %d)\n", st.name, st.size)
		fmt.sbprintf(&b, "#assert(align_of(%s) == %d)\n", st.name, st.align)
		for f in st.fields {
			fmt.sbprintf(&b, "#assert(offset_of(%s, %s) == %d)\n", st.name, f.name, f.offset)
		}
	}
	fmt.sbprintf(&b, "#assert(size_of(%s) == %d)\n", m.push.name, m.push.size)
	fmt.sbprintf(&b, "#assert(align_of(%s) == %d)\n", m.push.name, m.push.align)
	for f in m.push.fields {
		fmt.sbprintf(&b, "#assert(offset_of(%s, %s) == %d)\n", m.push.name, f.name, f.offset)
	}
	if m.stage == .Compute {
		fmt.sbprintf(&b, "#assert(%s_GROUP_SIZE == [3]u32{{%d, %d, %d}})\n", m.push.name, m.threadcount[0], m.threadcount[1], m.threadcount[2])
	}
	return strings.to_string(b)
}

destroy :: proc(m: ^Module) {
	if m == nil {
		return
	}
	jit_destroy(&m.program)
	virtual.arena_destroy(&m.arena)
	free(m)
}

// Finds a user uniform by name.
find_uniform :: proc(m: ^Module, name: string) -> (Uniform_Info, bool) {
	for u in m.uniforms {
		if u.name == name {
			return u, true
		}
	}
	return {}, false
}

// Writes float components of a user uniform (element `index` for arrays).
// Matrices take their columns in order; ints and bools are converted.
set_uniform :: proc(m: ^Module, block: []u8, name: string, values: []f32, index := 0) -> bool {
	u, ok := find_uniform(m, name)
	if !ok || index < 0 || index > max(u.count - 1, 0) {
		return false
	}
	et := elem_type(u.type)
	col_stride := odin_matrix_stride(et) if m.layout == .Oplat else 16
	write_values(block, u.offset + index * u.stride, et, values, col_stride)
	return true
}

// The vertex shader hosts draw oksl layers with, in GLSL: a quad in target
// pixels (location 0, vec2, y down) with uvs (location 1, vec2), which it
// writes at location 0 for the layer profiles' fragment shaders, and the
// target size in its block (`size`, vec4, xy used). A host compiles it
// once: compile(LAYER_VERTEX_GLSL, {profile = .Glsl, stage = .Vertex}).
LAYER_VERTEX_GLSL :: #load("testdata/layer.vert", string)
