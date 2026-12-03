// oksl compiles shaders to SPIR-V 1.6 and MSL, and to a program the CPU
// interpreter / JIT runs, with no external compiler. One front end (lexer,
// preprocessor, parser, checker) takes three kinds of source: SkSL (Skia
// runtime effects, `half4 main(float2 coord)`), Shadertoy's GLSL ES 3
// (`mainImage`, through `compile_shadertoy`) and GLSL ES fragment / vertex /
// compute shaders (`void main()`, `compile_glsl`). See README.md.
package oksl

import "core:fmt"
import "core:mem/virtual"
import "core:strings"

Options :: struct {
	// The kind of source (dialect.odin): Skia's SkSL effects, Shadertoy's
	// GLSL or a GLSL fragment / vertex / compute shader.
	profile:   Profile,
	// The pipeline stage (the profile's PROFILE_RULES stages).
	stage:     Stage,
	// Source preprocessed and checked ahead of the shader's own, whose
	// macros apply to it: a host's built-in declarations and #defines.
	// Its errors are the Prelude's; uniforms and inputs it declares that
	// the shader never uses are left out (GLSL profile).
	prelude:   string,
	// Shadertoy: return mainImage's colour as it is (unclamped, with its
	// alpha) rather than clamped and opaque, for a pass that renders into a
	// float target another pass reads (compile_program's buffers).
	unclamped: bool,
	// Skip outputs the host does not need.
	no_spirv:  bool,
	no_msl:    bool,
	no_cpu:    bool,
}

// A user uniform in the Odin uniform record (after the built-ins at OFFSET_USER).
Uniform_Info :: struct {
	name:   string,
	type:   Type,
	// Byte offset in the Odin uniform record.
	offset: int,
	// Bytes the uniform occupies (arrays: count * stride).
	size:   int,
	// Array element count, 0 for non-arrays.
	count:  int,
	// Byte stride between array elements (Odin layout).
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

// A struct member's reflection (Odin layout byte offset).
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

Module :: struct {
	// SPIR-V 1.6 module; entry point SPIRV_ENTRY ("main").
	spirv:          []u32,
	// Metal source; entry point MSL_ENTRY ("oksl_main").
	msl:            string,
	// The uniforms of the fixed-rule Odin uniform record.
	uniforms:       []Uniform_Info,
	// Size of the fixed-rule Odin uniform record in bytes (0 for shaders with
	// an explicit `push` block; their push block size is `push.size`).
	block_size:     int,
	// The inputs (INPUTS rows) the shader reads.
	inputs_used:    Inputs,
	// Channels the module binds: every declared `uniform shader`,
	// `uniform sampler2D` or `uniform sampler2DArray`, used or not, and
	// each iChannelN reachable code names; bind at least `num_samplers`
	// samplers.
	channels_used:  bit_set[0 ..< SAMPLER_COUNT],
	// The channels that are sampler2DArrays: bind 2D array textures.
	channel_arrays: bit_set[0 ..< SAMPLER_COUNT],
	num_samplers:   int,
	// The name each channel binds by: a `uniform shader` child, "iChannelN",
	// a `uniform sampler2D` or a `uniform sampler2DArray` ("" when unbound).
	channel_names:  [SAMPLER_COUNT]string,
	// Where the source first names each channel (for diagnostics).
	channel_pos:    [SAMPLER_COUNT]Pos,
	// Declared structs (`Type.strukt`) under the push block layout.
	structs:        []Buffer_Struct_Info,
	// Compute workgroup dimensions (`layout(local_size_*) in;`); zero for
	// graphics stages.
	threadcount:    [3]u32,
	profile:        Profile,
	stage:          Stage,
	// Push block reflection (zero when absent).
	push:           Push_Info,
	// Floats per vertex in the varyings' record (Stage_Var_Info.offset).
	varying_floats: int,
	stage_inputs:   []Stage_Var_Info,
	stage_outputs:  []Stage_Var_Info,
	program:        Program,
	arena:          virtual.Arena,
}

SPIRV_ENTRY :: "main"
MSL_ENTRY :: "oksl_main"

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
	unit_init(u, options.profile, context.allocator, buffer_pass = options.unclamped, stage = options.stage)
	if options.stage not_in PROFILE_RULES[options.profile].stages {
		append(&u.errors, Error{pos = {line = 1, col = 1, src = src}, code = .Stage_Unsupported, a = PROFILE_NAMES[options.profile], b = STAGE_NAMES[options.stage]})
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
	m.inputs_used = c.inputs_used
	uniforms := make([dynamic]Uniform_Info)
	for sid in c.uniforms {
		s := u.syms[sid]
		t := ty(u, s.type)
		size, _, _ := odin_layout(u, t)
		info := Uniform_Info{name = s.name, type = t, offset = s.index, size = size}
		if t.array > 0 {
			info.count = int(t.array)
			info.stride = odin_array_stride(u, t)
		}
		append(&uniforms, info)
	}
	m.uniforms = uniforms[:]
	Res_Pos :: struct {
		idx: int,
		pos: Pos,
	}
	update_pos :: proc(pos_out: ^[SAMPLER_COUNT]Pos, idx: int, pos: Pos) {
		if idx < 0 || pos.line <= 0 {
			return
		}
		best := &pos_out[idx]
		if best.line == 0 || pos.line < best.line || (pos.line == best.line && pos.col < best.col) {
			best^ = pos
		}
	}
	// Walk reachable functions and global initializers to find the earliest
	// source mention of each channel (ignore unreachable expressions), including
	// textureSize/.eval sites rewritten to `$channel_resolution[index]`.
	scan_channel_pos_expr :: proc(u: ^Unit, id: Expr_Id, ch_idx: []int, res_ch: []Res_Pos, pos_out: ^[SAMPLER_COUNT]Pos) {
		if id == 0 {
			return
		}
		if int(id) < len(res_ch) && res_ch[id].idx >= 0 {
			update_pos(pos_out, res_ch[id].idx, res_ch[id].pos)
		}
		e := u.exprs[id]
		if e.kind == .Ident && int(e.sym) < len(ch_idx) {
			update_pos(pos_out, ch_idx[e.sym], e.pos)
		}
		scan_channel_pos_expr(u, e.a, ch_idx, res_ch, pos_out)
		scan_channel_pos_expr(u, e.b, ch_idx, res_ch, pos_out)
		scan_channel_pos_expr(u, e.c, ch_idx, res_ch, pos_out)
		for a in list(u, e.args) {
			scan_channel_pos_expr(u, Expr_Id(a), ch_idx, res_ch, pos_out)
		}
	}
	scan_channel_pos_stmt :: proc(u: ^Unit, id: Stmt_Id, ch_idx: []int, res_ch: []Res_Pos, pos_out: ^[SAMPLER_COUNT]Pos) {
		if id == 0 {
			return
		}
		st := u.stmts[id]
		for b in list(u, st.body) {
			scan_channel_pos_stmt(u, Stmt_Id(b), ch_idx, res_ch, pos_out)
		}
		for d in list(u, st.decls) {
			scan_channel_pos_expr(u, u.vars[d].init, ch_idx, res_ch, pos_out)
		}
		scan_channel_pos_expr(u, st.expr, ch_idx, res_ch, pos_out)
		scan_channel_pos_stmt(u, st.init, ch_idx, res_ch, pos_out)
		scan_channel_pos_expr(u, st.step, ch_idx, res_ch, pos_out)
		scan_channel_pos_stmt(u, st.then_, ch_idx, res_ch, pos_out)
		scan_channel_pos_stmt(u, st.else_, ch_idx, res_ch, pos_out)
	}
	ch_idx := make([]int, len(u.syms), context.temp_allocator)
	for &idx in ch_idx {
		idx = -1
	}
	best_pos: [SAMPLER_COUNT]Pos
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
		m.channel_pos[i] = u.syms[ch].pos
		ch_idx[ch] = i
	}
	res_ch := make([]Res_Pos, len(u.exprs), context.temp_allocator)
	for &rp in res_ch {
		rp.idx = -1
	}
	for cr in c.channel_res_indices {
		if cr.expr != 0 && int(cr.expr) < len(res_ch) && cr.ch_sym != 0 && int(cr.ch_sym) < len(ch_idx) {
			res_ch[cr.expr] = {idx = ch_idx[cr.ch_sym], pos = cr.pos}
		}
	}
	for g in c.globals {
		if u.syms[g].decl != 0 {
			scan_channel_pos_expr(u, u.vars[u.syms[g].decl].init, ch_idx, res_ch, &best_pos)
		}
	}
	for f in c.funcs {
		scan_channel_pos_stmt(u, u.func_decls[u.funcs[f].decl].body, ch_idx, res_ch, &best_pos)
	}
	for ch, i in c.channels {
		if ch != 0 && best_pos[i].line > 0 {
			m.channel_pos[i] = best_pos[i]
		}
	}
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
	}
	if u.stage == .Compute {
		m.threadcount = c.local_size
	}
	inputs := make([dynamic]Stage_Var_Info)
	outputs := make([dynamic]Stage_Var_Info)
	for row in c.interface {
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
	if !options.no_spirv || !options.no_msl {
		inline_oplat_ptr_helpers(u, c)
	}
	if !options.no_spirv {
		m.spirv = emit_spirv(u, c)
	}
	if !options.no_msl {
		m.msl = emit_msl(u, c)
	}
	m.profile = u.profile
	m.stage = u.stage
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
	write_values(block, u.offset + index * u.stride, et, values, odin_matrix_stride(et))
	return true
}
