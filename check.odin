package oksl

import "core:container/bit_array"
import "core:fmt"
import "core:strings"

// Semantic analysis: resolves names and overloads, types every expression,
// adds implicit conversions, lowers sampling (SkSL's `child.eval`, GLSL's
// texture family) onto one explicit-lod sample and `saturate` onto clamp,
// lays out the uniform block, finds or synthesizes the entry point and
// rejects recursion. Where the profiles differ it consults PROFILE_RULES
// and the features they leave (dialect.odin).

Checked :: struct {
	// Reached functions, callees before callers; the last is the stage's
	// entry point (stage.odin).
	funcs:         []Func_Id,
	entry:         Func_Id,
	// What the entry reads and writes: stage inputs and outputs, then the
	// resources.
	interface:     []Interface_Var,
	// Private globals in declaration order (their decls hold initializers).
	globals:       []Sym_Id,
	shared_vars:   []Sym_Id,
	uniforms:      []Sym_Id,
	inputs_used:   Inputs,
	// The sampler symbol bound to each channel the shader uses.
	channels:      [SAMPLER_COUNT]Sym_Id,
	// Storage buffers and images in SDL_GPU binding order (readonly first,
	// then read-write / writeonly), and each buffer's declaration.
	buffers:        []Sym_Id,
	buffer_decls:   []Buffer_Decl_Id,
	images:         []Sym_Id,
	num_ro_buffers: int,
	num_ro_images:  int,
	local_size:     [3]u32,
	// Where each local_size_* was first declared.
	local_size_pos: [3]Pos,
	// Options.num_work_groups_uniform: gl_NumWorkGroups' uniform (0 when
	// unused or off).
	num_groups_uniform: Sym_Id,
	// (1 + taps) environments of block_stride bytes: `uniforms` holds the
	// first's, then each tap's copies (stage.odin).
	block_size:     int,
	block_stride:   int,
	taps:           int,
	// The block starts with the inputs (PROFILE_RULES' header).
	header:         bool,
	// Floats in the varyings' record (Interface_Var.offset).
	varying_floats: int,
	push:           Push_Checked,
	// Static (tex, smp) handle pairs / fixed-rule channels resolved for VM & backends.
	oplat_channels:     []Oplat_Channel,
	oplat_handle_exprs: map[Expr_Id]Oplat_Handle_Ref,
}

Oplat_Channel :: struct {
	tex:     Oplat_Handle_Ref,
	smp:     Oplat_Handle_Ref,
	arrayed: bool,
}

Push_Checked :: struct {
	present:       bool,
	fixed_rule:    bool,
	record_struct: i32,
	name:          string,
	instance:      string,
	pos:           Pos,
	size:          int,
	align:         int,
	fields:        []Sym_Id,
	channel_tex:   [SAMPLER_COUNT]Sym_Id,
	channel_smp:   [SAMPLER_COUNT]Sym_Id,
}

@(private)
is_prelude_src :: proc "contextless" (src: Source) -> bool {
	return src == .Prelude || src == .Vertex_Prelude || src == .Fragment_Prelude
}

@(private)
Checker :: struct {
	u:               ^Unit,
	rules:           ^Profile_Rules,
	struct_index:    map[string]i32,
	scopes:          [dynamic]map[string]Sym_Id,
	pending:         map[string][dynamic]Func_Decl_Id,
	resolved_decls:  []i32,
	by_name:         map[string][dynamic]Func_Id,
	globals:         [dynamic]Sym_Id,
	shared_vars:     [dynamic]Sym_Id,
	shared_bytes:    int,
	uniforms:        [dynamic]Sym_Id,
	// The symbol of each input (declared up front, or bound by a uniform
	// declaration), and the ones the shader uses.
	input_syms:      [Input]Sym_Id,
	inputs_used:     Inputs,
	channels:        [SAMPLER_COUNT]Sym_Id,
	buffers:         [dynamic]Sym_Id,
	buffer_decls:    [dynamic]Buffer_Decl_Id,
	images:          [dynamic]Sym_Id,
	num_ro_buffers:  int,
	num_ro_images:   int,
	local_size:      [3]u32,
	local_size_pos:  [3]Pos,
	local_size_seen: [3]bool,
	has_workgroup:   bool,
	workgroup_bad:   bool,
	// Channels the source names as iChannelN (GLSL keeps them for those).
	named_channels:  bit_set[0 ..< SAMPLER_COUNT],
	frag_coord:      Sym_Id,
	gl_frag_coord:   Sym_Id,
	gl_position:     Sym_Id,
	gl_front_facing: Sym_Id,
	gl_vertex_id:    Sym_Id,
	gl_instance_id:  Sym_Id,
	gl_sample_mask:  Sym_Id,
	gl_global_id:    Sym_Id,
	gl_local_id:     Sym_Id,
	gl_group_id:     Sym_Id,
	gl_num_groups:   Sym_Id,
	gl_local_index:  Sym_Id,
	gl_group_size:   Sym_Id,
	// The symbols the source names (statically used).
	used:          bit_array.Bit_Array,
	next_offset:   int,
	cur_func:      Func_Id,
	// Loops (for continue), and loops and switches (for break).
	loop_depth:    int,
	break_depth:   int,
	// The source's `in` and `out` variables, in declaration order.
	stage_vars:    [dynamic]Sym_Id,
	// Floats in the varyings' record (Interface_Var.offset).
	varying_floats: int,
	// Set while checking a synthesized entry, which writes gl_FragCoord or
	// sk_FragCoord.
	entry_writes:  bool,
	// Layout.Oplat push block tracking.
	has_push_top:       bool,
	push:               Push_Checked,
	push_sym:           Sym_Id,
	push_fields:        [dynamic]Sym_Id,
	oplat_handle_exprs: map[Expr_Id]Oplat_Handle_Ref,
}

check :: proc(u: ^Unit) -> (out: Checked, ok: bool) {
	context.allocator = u.allocator
	c := Checker {
		u                  = u,
		rules              = &PROFILE_RULES[u.profile],
		struct_index       = make(map[string]i32),
		scopes             = make([dynamic]map[string]Sym_Id),
		pending            = make(map[string][dynamic]Func_Decl_Id),
		resolved_decls     = make([]i32, len(u.func_decls)),
		by_name            = make(map[string][dynamic]Func_Id),
		globals            = make([dynamic]Sym_Id),
		shared_vars        = make([dynamic]Sym_Id),
		uniforms           = make([dynamic]Sym_Id),
		push_fields        = make([dynamic]Sym_Id),
		oplat_handle_exprs = make(map[Expr_Id]Oplat_Handle_Ref),
		local_size         = {1, 1, 1},
		next_offset        = OFFSET_USER if PROFILE_RULES[u.profile].header else 0,
		push               = {record_struct = -1},
	}
	error_count := len(u.errors)
	push_scope(&c)
	declare_inputs(&c)
	for t in u.tops {
		if t.kind == .Push {
			c.has_push_top = true
		}
		if t.kind == .Func {
			name := u.func_decls[t.fn].name
			l := c.pending[name]
			append(&l, t.fn)
			c.pending[name] = l
		}
	}
	for t in u.tops {
		switch t.kind {
		case .Struct:
			declare_struct(&c, t.strukt)
		case .Buffer:
			declare_buffer(&c, t.buffer)
		case .Push:
			declare_push(&c, Push_Decl_Id(t.vars.start))
		case .Workgroup:
			check_workgroup(&c, t.vars)
		case .Vars:
			// Index rather than hold a `list` slice: checking can grow u.ids
			// (saturate, eval), which would leave the slice dangling.
			for k in 0 ..< t.vars.count {
				declare_global(&c, Var_Id(u.ids[t.vars.start + k]))
			}
		case .Func:
			f := resolve_func_decl(&c, t.fn)
			if f != 0 && u.func_decls[t.fn].body != 0 {
				check_body(&c, f, t.fn)
			}
		}
	}
	if u.stage == .Compute && !c.has_workgroup && len(u.errors) == error_count {
		add_error(&c, {line = 1, col = 1}, .Missing_Local_Size)
	}
	if u.stage == .Compute && (len(c.buffers) > 0 || c.push.present) {
		for e in u.exprs {
			if e.kind == .Buffer_Load && e.value == 0 {
				sym := u.syms[e.sym]
				wo := sym.writeonly if sym.storage == .Push_Ptr else u.buffer_decls[c.buffer_decls[sym.index]].writeonly
				if wo {
					add_error(&c, e.pos, .Write_Only, sym.name)
				}
			}
		}
	}
	if u.stage == .Compute {
		infer_image_param_formats(&c)
		order_compute_resources(&c)
	}

	// The adapters check like user code, so they come before the tables
	// are copied out.
	main: Func_Id
	switch c.rules.entry {
	case .Main:
		main = find_main(&c)
	case .Main_Image:
		main = shadertoy_entry(&c)
	case .Void_Main:
		main = void_main(&c)
	}
	// Every use is known once the source is checked (the entry adds none).
	if !c.rules.header {
		layout_used_uniforms(&c)
	}
	if u.layout == .Oplat {
		if c.has_push_top {
			for id in c.uniforms {
				add_error(&c, u.syms[id].pos, .Push_Mixed_Decl, u.syms[id].name, a = "uniform")
			}
		} else {
			has_channels := false
			for ch in c.channels {
				if ch != 0 {
					has_channels = true
					break
				}
			}
			if c.rules.header || len(c.uniforms) > 0 || has_channels {
				layout_oplat_fixed_rule(&c)
			}
		}
	}
	if main != 0 && len(u.errors) == error_count {
		// What main and the globals' initializers reach, callees first: the
		// taps copy it (when it is sound), the entry comes last.
		reached := order_functions(&c, main)
		out.entry, out.interface = stage_entry(&c, main, &reached if len(u.errors) == error_count else nil)
		if len(u.errors) == error_count && out.entry != 0 {
			append(&reached, out.entry)
			out.funcs = reached[:]
			if u.layout == .Oplat {
				out.oplat_channels = collect_oplat_channels(&c, out.entry)
			}
		}
	}
	out.globals = c.globals[:]
	out.shared_vars = c.shared_vars[:]
	out.uniforms = c.uniforms[:]
	out.inputs_used = c.inputs_used
	out.channels = c.channels
	out.buffers = c.buffers[:]
	out.buffer_decls = c.buffer_decls[:]
	out.images = c.images[:]
	out.num_ro_buffers = c.num_ro_buffers
	out.num_ro_images = c.num_ro_images
	out.local_size = c.local_size
	out.local_size_pos = c.local_size_pos
	if c.u.num_groups_uniform {
		out.num_groups_uniform = c.gl_num_groups
	}
	if c.push.fixed_rule {
		out.block_stride = c.next_offset
		out.block_size = c.next_offset
	} else {
		out.block_stride = round_up(c.next_offset, 16)
		out.taps = len(u.taps)
		out.block_size = out.block_stride * (1 + out.taps)
	}
	out.header = c.rules.header
	out.varying_floats = c.varying_floats
	out.push = c.push
	out.push.fields = c.push_fields[:]
	out.oplat_handle_exprs = c.oplat_handle_exprs
	return out, len(u.errors) == error_count
}

// SkSL's entry: `half4 main(float2 coord)`.
@(private)
find_main :: proc(c: ^Checker) -> (entry: Func_Id) {
	u := c.u
	v2, v4 := vec_type(.Float, 2), vec_type(.Float, 4)
	mains := c.by_name["main"]
	for f in mains {
		ps := fparams(u, f)
		if ty(u, u.funcs[f].ret) == v4 && len(ps) == 1 && ty(u, ps[0].type) == v2 && ps[0].qual == .In {
			entry = f
		} else {
			add_error(c, u.func_decls[u.funcs[f].decl].pos, .Entry_Signature)
		}
	}
	if entry == 0 && len(mains) == 0 {
		if images := c.by_name["mainImage"]; len(images) > 0 {
			add_error(c, u.func_decls[u.funcs[images[0]].decl].pos, .Sksl_Main_Image)
		} else {
			add_error(c, {line = 1, col = 1}, .No_Entry)
		}
	} else if entry != 0 && !u.funcs[entry].defined {
		add_error(c, u.func_decls[u.funcs[entry].decl].pos, .Entry_No_Body, u.funcs[entry].name)
	}
	return entry
}

@(private)
add_error :: proc(ck: ^Checker, pos: Pos, code: Error_Code, name := "", a := "", b := "", c := "", n: i64 = 0, m: i64 = 0) {
	append(&ck.u.errors, Error{pos = pos, code = code, name = name, a = a, b = b, c = c, n = n, m = m})
}

// Declares the dialect's inputs (GLSL: Shadertoy's) in the global scope.
// They count as used once referenced. Channels the source names keep
// their slot; a `uniform sampler2D` takes a free one.
@(private)
declare_inputs :: proc(c: ^Checker) {
	u := c.u
	for in_ in c.rules.inputs {
		info := INPUTS[in_]
		s := Symbol{name = info.name, type = intern(u, info.type), index = input_offset(in_, u.layout), is_const = true}
		s.storage = .Channel if in_ in CHANNEL_INPUTS else .Builtin_Uniform
		c.input_syms[in_] = add_sym(c, s)
		declare(c, c.input_syms[in_])
	}
	if c.rules.inputs & CHANNEL_INPUTS == {} {
		return
	}
	for e in u.exprs {
		if e.kind != .Ident || len(e.name) != len("iChannel0") || !strings.has_prefix(e.name, "iChannel") {
			continue
		}
		if n := int(e.name[len(e.name) - 1]) - '0'; n >= 0 && n < CHANNEL_COUNT {
			c.named_channels += {n}
		}
	}
}

// Marks a referenced input symbol used.
@(private)
use_input :: proc(c: ^Checker, s: Sym_Id) {
	sym := c.u.syms[s]
	#partial switch sym.storage {
	case .Builtin_Uniform:
		if in_, ok := input_at_offset(sym.index, c.u.layout); ok {
			c.inputs_used += {in_}
		}
	case .Channel:
		c.channels[sym.index] = s
		c.inputs_used += {Input(int(Input.Channel0) + sym.index)}
	}
}

@(private)
tn :: proc(c: ^Checker, t: Type) -> string {
	return type_name(c.u, t, c.u.allocator)
}

@(private)
push_scope :: proc(c: ^Checker) {
	append(&c.scopes, make(map[string]Sym_Id))
}

@(private)
pop_scope :: proc(c: ^Checker) {
	pop(&c.scopes)
}

@(private)
add_sym :: proc(c: ^Checker, s: Symbol) -> Sym_Id {
	id := Sym_Id(len(c.u.syms))
	append(&c.u.syms, s)
	return id
}

@(private)
declare :: proc(c: ^Checker, id: Sym_Id) {
	s := c.u.syms[id]
	scope := &c.scopes[len(c.scopes) - 1]
	if prev, exists := scope[s.name]; exists {
		pp := c.u.syms[prev].pos
		add_error(c, s.pos, .Already_Declared_At, s.name, n = i64(pp.line), m = i64(pp.col))
		return
	}
	scope[s.name] = id
}

@(private)
lookup :: proc(c: ^Checker, name: string) -> Sym_Id {
	#reverse for scope in c.scopes {
		if s, ok := scope[name]; ok {
			return s
		}
	}
	return builtin_symbol(c, name)
}

// The uniform input a declaration `uniform <t> <name>;` binds to.
@(private)
uniform_input :: proc(name: string) -> (Input, bool) {
	for in_ in UNIFORM_INPUTS {
		if INPUTS[in_].name == name {
			return in_, true
		}
	}
	return {}, false
}

// Names nobody declares: `sk_FragCoord` (SkSL), `gl_FragCoord` (GLSL,
// written by the Shadertoy entry), and the channel sizes sampling lowers to
// (`$` keeps the name out of reach of source code; it shares the
// iChannelResolution input).
@(private)
builtin_symbol :: proc(c: ^Checker, name: string) -> Sym_Id {
	v4 := vec_type(.Float, 4)
	switch name {
	case "sk_FragCoord":
		if .Sk_Frag_Coord not_in c.u.features {
			return 0
		}
		if c.frag_coord == 0 {
			c.frag_coord = add_sym(c, Symbol{name = name, type = intern(c.u, v4), storage = .Global, is_const = true})
			append(&c.globals, c.frag_coord)
		}
		return c.frag_coord
	case "gl_FragCoord":
		if .Gl_Frag_Coord not_in c.u.features {
			return 0
		}
		if c.gl_frag_coord == 0 {
			// Shadertoy's is a global its entry adapter sets; a GLSL
			// fragment shader's is the stage's input.
			s := Symbol{name = name, type = intern(c.u, v4), storage = .Global, is_const = true}
			if c.rules.entry == .Void_Main {
				s.storage = .Stage_In
			}
			c.gl_frag_coord = add_sym(c, s)
			if s.storage == .Global {
				append(&c.globals, c.gl_frag_coord)
			}
		}
		return c.gl_frag_coord
	case "gl_Position":
		if .Gl_Position not_in c.u.features {
			return 0
		}
		if c.gl_position == 0 {
			c.gl_position = add_sym(c, Symbol{name = name, type = intern(c.u, v4), storage = .Stage_Out})
		}
		return c.gl_position
	case "gl_FrontFacing":
		if .Gl_Front_Facing not_in c.u.features {
			return 0
		}
		if c.gl_front_facing == 0 {
			c.gl_front_facing = add_sym(c, Symbol{name = name, type = intern(c.u, T_BOOL), storage = .Stage_In, is_const = true})
		}
		return c.gl_front_facing
	case "gl_VertexID":
		if .Gl_Vertex_ID not_in c.u.features {
			return 0
		}
		if c.gl_vertex_id == 0 {
			c.gl_vertex_id = add_sym(c, Symbol{name = name, type = intern(c.u, T_INT), storage = .Stage_In, is_const = true})
		}
		return c.gl_vertex_id
	case "gl_InstanceID":
		if .Gl_Instance_ID not_in c.u.features {
			return 0
		}
		if c.gl_instance_id == 0 {
			c.gl_instance_id = add_sym(c, Symbol{name = name, type = intern(c.u, T_INT), storage = .Stage_In, is_const = true})
		}
		return c.gl_instance_id
	case "gl_SampleMask":
		if .Gl_Sample_Mask not_in c.u.features {
			return 0
		}
		if c.gl_sample_mask == 0 {
			c.gl_sample_mask = add_sym(c, Symbol{name = name, type = intern(c.u, Type{base = .Int, rows = 1, array = 1}), storage = .Stage_Out})
		}
		return c.gl_sample_mask
	case "gl_GlobalInvocationID":
		if .Compute_Ids not_in c.u.features {
			return 0
		}
		if c.gl_global_id == 0 {
			c.gl_global_id = add_sym(c, Symbol{name = name, type = intern(c.u, vec_type(.Uint, 3)), storage = .Stage_In, is_const = true})
		}
		return c.gl_global_id
	case "gl_LocalInvocationID":
		if .Compute_Ids not_in c.u.features {
			return 0
		}
		if c.gl_local_id == 0 {
			c.gl_local_id = add_sym(c, Symbol{name = name, type = intern(c.u, vec_type(.Uint, 3)), storage = .Stage_In, is_const = true})
		}
		return c.gl_local_id
	case "gl_WorkGroupID":
		if .Compute_Ids not_in c.u.features {
			return 0
		}
		if c.gl_group_id == 0 {
			c.gl_group_id = add_sym(c, Symbol{name = name, type = intern(c.u, vec_type(.Uint, 3)), storage = .Stage_In, is_const = true})
		}
		return c.gl_group_id
	case "gl_NumWorkGroups":
		if .Compute_Ids not_in c.u.features {
			return 0
		}
		if c.gl_num_groups == 0 {
			if c.u.num_groups_uniform {
				// A uniform of the block on the GPU (laid out with the used
				// ones); the CPU reads it from run_compute's groups.
				c.gl_num_groups = add_sym(c, Symbol{name = NUM_GROUPS_SYM, type = intern(c.u, vec_type(.Uint, 3)), storage = .Uniform, is_const = true, index = -1})
				append(&c.uniforms, c.gl_num_groups)
			} else {
				c.gl_num_groups = add_sym(c, Symbol{name = name, type = intern(c.u, vec_type(.Uint, 3)), storage = .Stage_In, is_const = true})
			}
		}
		return c.gl_num_groups
	case "gl_LocalInvocationIndex":
		if .Compute_Ids not_in c.u.features {
			return 0
		}
		if c.gl_local_index == 0 {
			c.gl_local_index = add_sym(c, Symbol{name = name, type = intern(c.u, T_UINT), storage = .Stage_In, is_const = true})
		}
		return c.gl_local_index
	case "gl_WorkGroupSize":
		if .Compute_Ids not_in c.u.features {
			return 0
		}
		if c.gl_group_size == 0 {
			c.gl_group_size = add_sym(c, Symbol{name = name, type = intern(c.u, vec_type(.Uint, 3)), storage = .Work_Group_Size, is_const = true})
		}
		return c.gl_group_size
	case "$channel_resolution":
		in_ := Input.Channel_Resolution
		if c.input_syms[in_] == 0 {
			info := INPUTS[in_]
			c.input_syms[in_] = add_sym(c, Symbol{name = name, type = intern(c.u, info.type), storage = .Builtin_Uniform, index = input_offset(in_, c.u.layout), is_const = true})
		}
		c.inputs_used += {in_}
		return c.input_syms[in_]
	}
	return 0
}

// ---- types ---------------------------------------------------------------------------

// The type of a spec (plus a declarator array size). Unsized arrays get
// array = -1 for the initializer to size.
@(private)
resolve_type :: proc(c: ^Checker, spec_id: Spec_Id, array_size: Expr_Id = 0, unsized := false) -> Type {
	u := c.u
	if spec_id == 0 {
		return T_ERROR
	}
	spec := u.specs[spec_id]
	t: Type
	if bt, is_builtin := builtin_type(spec.name, u.dialect, u.layout == .Oplat && u.profile == .Glsl); is_builtin {
		t = bt
	} else if idx, is_struct := c.struct_index[spec.name]; is_struct {
		t = Type{base = .Struct, strukt = idx}
	} else {
		add_error(c, spec.pos, .Unknown_Type, spec.name)
		return T_ERROR
	}
	if spec.array_size != 0 && array_size != 0 {
		add_error(c, spec.pos, .Array_Of_Arrays)
		return T_ERROR
	}
	size_expr := spec.array_size if spec.array_size != 0 else array_size
	if size_expr != 0 {
		check_expr(c, size_expr)
		n, ok := const_int(c, size_expr)
		if !ok {
			add_error(c, u.exprs[size_expr].pos, .Array_Size_Constant)
			return T_ERROR
		}
		if n <= 0 || n > i64(max(i32)) {
			add_error(c, u.exprs[size_expr].pos, .Array_Size_Positive)
			return T_ERROR
		}
		t.array = i32(n)
	} else if spec.unsized || unsized {
		t.array = -1
	}
	return t
}

@(private)
declare_struct :: proc(c: ^Checker, sd_id: Struct_Decl_Id) {
	u := c.u
	sd := u.struct_decls[sd_id]
	if _, exists := c.struct_index[sd.name]; exists {
		add_error(c, sd.pos, .Struct_Redeclared, sd.name)
		return
	}
	fields := make([dynamic]Struct_Field, context.temp_allocator)
	for i in sd.fields.start ..< sd.fields.start + sd.fields.count {
		f := u.vars[i]
		ft := resolve_type(c, f.spec, f.array_size)
		if ft.base == .Sampler || ft.base == .Image || (is_handle(elem_type(ft)) && (u.layout != .Oplat || ft.array < 0)) {
			a := image_base_name(ft) if ft.base == .Image else tn(c, ft)
			add_error(c, f.pos, .Struct_Sampler, a = a)
		}
		append(&fields, Struct_Field{f.name, intern(u, ft)})
	}
	idx := i32(len(u.structs))
	append(&u.structs, Struct_Info{sd.name, {u32(len(u.fields)), u32(len(fields))}})
	append(&u.fields, ..fields[:])
	c.struct_index[sd.name] = idx
}

// Checks a variable's initializer against its type, sizing unsized arrays.
@(private)
check_init :: proc(c: ^Checker, v: Var_Id, t: ^Type) {
	u := c.u
	init := u.vars[v].init
	if init == 0 {
		return
	}
	it := check_expr(c, init)
	if t.array < 0 && is_array(it) {
		t.array = it.array
	}
	if is_error(it) {
		return
	}
	nid, ok := coerce(c, init, t^)
	u.vars[v].init = nid
	if !ok {
		add_error(c, u.exprs[init].pos, .Init_Mismatch, u.vars[v].name, a = tn(c, t^), b = tn(c, it))
	}
}

// A storage buffer block (parse_buffer_block): one runtime-sized array of
// buffer elements, std430 (readonly outside compute). The symbol is the
// instance, or the member without one; accesses are Buffer_Loads.
@(private)
declare_buffer :: proc(c: ^Checker, b: Buffer_Decl_Id) {
	u := c.u
	bd := u.buffer_decls[b]
	if u.layout == .Oplat {
		if c.has_push_top {
			add_error(c, bd.pos, .Push_Mixed_Decl, bd.block, a = "buffer")
		} else {
			add_error(c, bd.pos, .Oplat_Unsupported_Resource, a = "buffer")
		}
		return
	}
	v := Var_Id(bd.members.start)
	if bd.members.count != 1 || !u.vars[v].unsized {
		add_error(c, bd.pos, .Buffer_Member, bd.block)
		return
	}
	d := u.vars[v]
	t := resolve_type(c, d.spec, 0, false)
	if is_error(t) {
		return
	}
	switch {
	case bd.readonly && bd.writeonly:
		add_error(c, bd.pos, .Readonly_Writeonly, bd.block)
		return
	case !bd.readonly && .Writable_Buffers not_in u.features:
		add_error(c, d.pos, .Buffer_Writable, bd.block)
		return
	case bd.packing != "" && bd.packing != "std430":
		add_error(c, d.pos, .Buffer_Layout, bd.block, a = bd.packing)
		return
	case bd.bad_layout:
		return
	}
	if _, _, ok := std430(u, t); !ok {
		add_error(c, d.pos, .Buffer_Element, a = tn(c, t))
		return
	}
	if len(c.buffers) >= 256 {
		add_error(c, bd.pos, .Too_Many_Channels, a = "storage buffer", n = 256)
		return
	}
	name := bd.instance if bd.instance != "" else d.name
	id := add_sym(c, Symbol{name = name, pos = d.pos, type = intern(u, t), storage = .Buffer, is_const = bd.readonly, index = len(c.buffers), decl = v})
	append(&c.buffers, id)
	append(&c.buffer_decls, b)
	u.vars[v].sym = id
	declare(c, id)
}

// Validates a push field type recursively for Odin layout compatibility (no
// bools, no non-square matrices, no empty structs or opaque handles).
@(private)
validate_push_field_type :: proc(c: ^Checker, pos: Pos, field_name: string, t: Type) -> bool {
	u := c.u
	if t.array > 0 {
		return validate_push_field_type(c, pos, field_name, elem_type(t))
	}
	if is_matrix(t) {
		if t.cols != t.rows {
			add_error(c, pos, .Push_Matrix_Shape, field_name, a = tn(c, t))
			return false
		}
		return true
	}
	switch t.base {
	case .Float, .Int, .Uint:
		return true
	case .Bool:
		add_error(c, pos, .Push_Bool, field_name, a = tn(c, t))
		return false
	case .Struct:
		fields := struct_fields(u, t.strukt)
		if len(fields) == 0 {
			add_error(c, pos, .Push_Empty, u.structs[t.strukt].name)
			return false
		}
		ok := true
		for f in fields {
			if !validate_push_field_type(c, pos, field_name, ty(u, f.type)) {
				ok = false
			}
		}
		return ok
	case .Sampler, .Texture, .Sampler_Handle:
		add_error(c, pos, .Push_Unsupported_Field, field_name, a = tn(c, t))
		return false
	case .Image:
		add_error(c, pos, .Push_Unsupported_Field, field_name, a = image_base_name(t))
		return false
	case .Void:
		add_error(c, pos, .Push_Unsupported_Field, field_name, a = tn(c, t))
		return false
	}
	return false
}

// Validates a pointer pointee type under Odin layout: scalars/vectors of
// 32-bit float/int/uint, square matrices, and structs and fixed arrays of those.
@(private)
validate_pointer_pointee :: proc(c: ^Checker, pos: Pos, field_name: string, t: Type, allow_array := false) -> bool {
	u := c.u
	if t.array < 0 {
		add_error(c, pos, .Push_Pointer_Element, field_name, a = tn(c, t))
		return false
	}
	if t.array > 0 {
		if !allow_array {
			add_error(c, pos, .Push_Pointer_Element, field_name, a = tn(c, t))
			return false
		}
		return validate_pointer_pointee(c, pos, field_name, elem_type(t), true)
	}
	if is_matrix(t) {
		if t.cols != t.rows {
			add_error(c, pos, .Push_Pointer_Element, field_name, a = tn(c, t))
			return false
		}
		return true
	}
	switch t.base {
	case .Float, .Int, .Uint:
		return true
	case .Struct:
		fields := struct_fields(u, t.strukt)
		if len(fields) == 0 {
			add_error(c, pos, .Push_Pointer_Element, field_name, a = u.structs[t.strukt].name)
			return false
		}
		ok := true
		for f in fields {
			if !validate_pointer_pointee(c, pos, field_name, ty(u, f.type), true) {
				ok = false
			}
		}
		return ok
	case .Texture, .Sampler_Handle:
		if !allow_array {
			add_error(c, pos, .Push_Pointer_Element, field_name, a = tn(c, t))
			return false
		}
		return true
	case .Bool, .Sampler, .Void:
		add_error(c, pos, .Push_Pointer_Element, field_name, a = tn(c, t))
		return false
	case .Image:
		add_error(c, pos, .Push_Pointer_Element, field_name, a = image_base_name(t))
		return false
	}
	return false
}

// `push Name { fields } inst;` (Layout.Oplat, GLSL profile).
@(private)
declare_push :: proc(c: ^Checker, id: Push_Decl_Id) {
	u := c.u
	pd := u.push_decls[id]
	if u.layout != .Oplat {
		add_error(c, pd.pos, .Push_Layout, pd.name)
		return
	}
	if u.profile != .Glsl {
		add_error(c, pd.pos, .Push_Profile, pd.name)
		return
	}
	if c.push.present {
		add_error(c, pd.pos, .Push_Duplicate, pd.name, n = i64(c.push.pos.line), m = i64(c.push.pos.col))
		return
	}
	c.push.present = true
	c.push.name = pd.name
	c.push.instance = pd.instance
	c.push.pos = pd.pos
	if pd.fields.count == 0 {
		add_error(c, pd.pos, .Push_Empty, pd.name)
		return
	}
	seen_fields := make(map[string]Pos, context.temp_allocator)
	off := 0
	max_align := 1
	layout_ok := true
	for fi in pd.fields.start ..< pd.fields.start + pd.fields.count {
		f := &u.push_fields[fi]
		if prev, dup := seen_fields[f.name]; dup {
			add_error(c, f.pos, .Already_Declared_At, f.name, n = i64(prev.line), m = i64(prev.col))
			layout_ok = false
			continue
		}
		seen_fields[f.name] = f.pos
		if f.is_pointer {
			if f.has_layout {
				if !f.bad_layout {
					add_error(c, f.pos, .Push_Unsupported_Field, f.name, a = "layout")
				}
				layout_ok = false
				continue
			}
			if u.stage != .Compute {
				if !f.readonly || f.writeonly || f.other_qual {
					add_error(c, f.pos, .Push_Pointer_Readonly, f.name)
					layout_ok = false
					continue
				}
			} else {
				if f.readonly && f.writeonly {
					add_error(c, f.pos, .Readonly_Writeonly, f.name)
					layout_ok = false
					continue
				}
				if f.other_qual {
					add_error(c, f.pos, .Push_Unsupported_Field, f.name, a = "qualifier")
					layout_ok = false
					continue
				}
			}
			if f.double_ptr {
				add_error(c, f.pos, .Push_Pointer_Element, f.name, a = "pointer")
				layout_ok = false
				continue
			}
			if f.handle_kind != "" {
				add_error(c, f.pos, .Push_Pointer_Element, f.name, a = f.handle_kind)
				layout_ok = false
				continue
			}
			pt := resolve_type(c, f.spec, 0, false)
			if is_error(pt) {
				layout_ok = false
				continue
			}
			if f.array_size != 0 || f.unsized {
				at := resolve_type(c, f.spec, f.array_size, f.unsized)
				add_error(c, f.pos, .Push_Pointer_Element, f.name, a = tn(c, at) if !is_error(at) else "array")
				layout_ok = false
				continue
			}
			if !validate_pointer_pointee(c, f.pos, f.name, pt) {
				layout_ok = false
				continue
			}
			if _, _, ok := odin_layout(u, pt); !ok {
				layout_ok = false
				continue
			}
			off = round_up(off, GPU_PTR_ALIGN)
			sym := Symbol {
				name      = f.name,
				type      = intern(u, pt),
				storage   = .Push_Ptr,
				is_const  = true,
				readonly  = f.readonly,
				writeonly = f.writeonly,
				pos       = f.pos,
				index     = off,
			}
			sid := add_sym(c, sym)
			f.sym = sid
			append(&c.push_fields, sid)
			if pd.instance == "" {
				declare(c, sid)
			}
			off += GPU_PTR_SIZE
			max_align = max(max_align, GPU_PTR_ALIGN)
			continue
		}
		if f.handle_kind != "" {
			if f.has_layout {
				if !f.bad_layout {
					add_error(c, f.pos, .Push_Unsupported_Field, f.name, a = "layout")
				}
				layout_ok = false
				continue
			}
			if f.handle_kind == "texture2D" || f.handle_kind == "texture2DArray" || f.handle_kind == "sampler" {
				if f.readonly || f.writeonly || f.other_qual {
					add_error(c, f.pos, .Push_Unsupported_Field, f.name, a = f.handle_kind)
					layout_ok = false
					continue
				}
				if f.array_size != 0 || f.unsized {
					add_error(c, f.pos, .Sampler_Array, a = f.handle_kind)
					layout_ok = false
					continue
				}
				ht := T_SAMPLER_HANDLE if f.handle_kind == "sampler" else (T_TEXTURE_2D_ARRAY if f.handle_kind == "texture2DArray" else T_TEXTURE_2D)
				hs := Storage.Push_Sampler if f.handle_kind == "sampler" else .Push_Texture
				off = round_up(off, HANDLE_ALIGN)
				sym := Symbol {
					name     = f.name,
					type     = intern(u, ht),
					storage  = hs,
					is_const = true,
					pos      = f.pos,
					index    = off,
				}
				sid := add_sym(c, sym)
				f.sym = sid
				append(&c.push_fields, sid)
				if pd.instance == "" {
					declare(c, sid)
				}
				off += HANDLE_SIZE
				max_align = max(max_align, HANDLE_ALIGN)
				continue
			}
			add_error(c, f.pos, .Push_Unsupported_Field, f.name, a = f.handle_kind)
			layout_ok = false
			continue
		}
		ft := resolve_type(c, f.spec, f.array_size, f.unsized)
		if is_error(ft) {
			layout_ok = false
			continue
		}
		if ft.base == .Sampler {
			add_error(c, f.pos, .Push_Unsupported_Field, f.name, a = tn(c, ft))
			layout_ok = false
			continue
		}
		if ft.base == .Image {
			if f.other_qual {
				add_error(c, f.pos, .Push_Unsupported_Field, f.name, a = "qualifier")
				layout_ok = false
				continue
			}
			if .Storage_Images in u.features && f.readonly && !f.writeonly {
				add_error(c, f.pos, .Push_Image_Readonly, f.name)
				layout_ok = false
				continue
			}
			if !validate_image_type(c, f.pos, f.name, &ft, f.format, f.readonly, f.writeonly, f.bad_layout) {
				layout_ok = false
				continue
			}
			off = round_up(off, HANDLE_ALIGN)
			sym := Symbol {
				name     = f.name,
				type     = intern(u, ft),
				storage  = .Push_Image,
				is_const = true,
				pos      = f.pos,
				index    = off,
			}
			sid := add_sym(c, sym)
			f.sym = sid
			append(&c.push_fields, sid)
			if pd.instance == "" {
				declare(c, sid)
			}
			off += HANDLE_SIZE
			max_align = max(max_align, HANDLE_ALIGN)
			continue
		}
		if f.has_layout {
			if !f.bad_layout {
				add_error(c, f.pos, .Push_Unsupported_Field, f.name, a = "layout")
			}
			layout_ok = false
			continue
		}
		if f.readonly || f.writeonly || f.other_qual {
			add_error(c, f.pos, .Push_Unsupported_Field, f.name, a = "qualifier")
			layout_ok = false
			continue
		}
		if ft.array < 0 {
			add_error(c, f.pos, .Push_Unsupported_Field, f.name, a = "unsized array")
			layout_ok = false
			continue
		}
		if !validate_push_field_type(c, f.pos, f.name, ft) {
			layout_ok = false
			continue
		}
		fsize, falign, ok := odin_layout(u, ft)
		if !ok {
			layout_ok = false
			continue
		}
		off = round_up(off, falign)
		sym := Symbol {
			name     = f.name,
			type     = intern(u, ft),
			storage  = .Push_Field,
			is_const = true,
			pos      = f.pos,
			index    = off,
		}
		sid := add_sym(c, sym)
		f.sym = sid
		append(&c.push_fields, sid)
		if pd.instance == "" {
			declare(c, sid)
		}
		off += fsize
		max_align = max(max_align, falign)
	}
	if pd.instance != "" {
		c.push_sym = add_sym(c, Symbol{
			name     = pd.instance,
			type     = 0,
			storage  = .Push_Block,
			is_const = true,
			pos      = pd.pos,
		})
		declare(c, c.push_sym)
	}
	if layout_ok {
		c.push.align = max_align
		c.push.size = round_up(off, max_align)
		if c.push.size > PUSH_MAX_BYTES {
			add_error(c, pd.pos, .Push_Too_Large, pd.name, n = i64(c.push.size), m = PUSH_MAX_BYTES)
		}
	}
}

@(private)
check_workgroup :: proc(c: ^Checker, wg: Range) {
	u := c.u
	if wg.count == 0 {
		return
	}
	if u.stage != .Compute {
		add_error(c, u.workgroups[wg.start].pos, .Compute_Only, "layout(local_size_*)")
		return
	}
	axis_names := [3]string{"local_size_x", "local_size_y", "local_size_z"}
	decl_size := [3]i64{1, 1, 1}
	decl_pos: [3]Pos
	seen: [3]bool
	had_err := false
	first_pos := u.workgroups[wg.start].pos
	for wi in wg.start ..< wg.start + wg.count {
		item := u.workgroups[wi]
		aname := axis_names[item.axis]
		v := item.value
		if v <= 0 {
			add_error(c, item.pos, .Local_Size_Positive, aname, n = v)
			had_err = true
			continue
		}
		if v > 1024 {
			add_error(c, item.pos, .Local_Size_Max, n = v, m = 1024)
			had_err = true
			continue
		}
		if seen[item.axis] && decl_size[item.axis] != v {
			add_error(c, item.pos, .Local_Size_Conflict, aname, n = decl_size[item.axis], m = v)
			had_err = true
			continue
		}
		if !seen[item.axis] {
			decl_pos[item.axis] = item.pos
		}
		seen[item.axis] = true
		decl_size[item.axis] = v
	}
	if had_err {
		if !c.has_workgroup {
			c.local_size = {1, 1, 1}
			c.has_workgroup = true
			c.workgroup_bad = true
		}
		return
	}
	prod := decl_size[0] * decl_size[1] * decl_size[2]
	if prod > 1024 {
		add_error(c, first_pos, .Local_Size_Max, n = prod, m = 1024)
		if !c.has_workgroup {
			c.local_size = {1, 1, 1}
			c.has_workgroup = true
			c.workgroup_bad = true
		}
		return
	}
	if c.has_workgroup && !c.workgroup_bad {
		for a in 0 ..< 3 {
			if seen[a] && c.local_size_seen[a] && u32(decl_size[a]) != c.local_size[a] {
				add_error(c, decl_pos[a], .Local_Size_Conflict, axis_names[a], n = i64(c.local_size[a]), m = decl_size[a])
				return
			}
		}
		for a in 0 ..< 3 {
			if seen[a] != c.local_size_seen[a] {
				pos := decl_pos[a] if seen[a] else first_pos
				add_error(c, pos, .Local_Size_Redeclared, axis_names[a], a = "with" if seen[a] else "without")
				return
			}
		}
	}
	if !c.workgroup_bad {
		if !c.has_workgroup {
			c.local_size_pos = decl_pos
		}
		c.local_size = {u32(decl_size[0]), u32(decl_size[1]), u32(decl_size[2])}
		c.local_size_seen = seen
		c.has_workgroup = true
	}
}

@(private)
validate_image_type :: proc(c: ^Checker, pos: Pos, name: string, t: ^Type, format: Image_Format, readonly, writeonly, bad_layout: bool) -> bool {
	u := c.u
	if .Storage_Images not_in u.features {
		add_error(c, pos, missing_feature(u.profile, u.stage, .Storage_Images), image_base_name(t^))
		return false
	}
	if t.array != 0 {
		add_error(c, pos, .Sampler_Array, a = image_base_name(t^))
		return false
	}
	if readonly && writeonly {
		add_error(c, pos, .Readonly_Writeonly, name)
		return false
	}
	if bad_layout {
		return false
	}
	if format == .None {
		add_error(c, pos, .Image_Format_Required, name)
		return false
	}
	want_base := image_format_base(format)
	if image_texel_base(t^) != want_base {
		want_img := "image2D" if want_base == .Float else ("uimage2D" if want_base == .Uint else "iimage2D")
		add_error(c, pos, .Image_Format_Mismatch, a = IMAGE_FORMAT_NAMES[format], b = image_base_name(t^), c = want_img)
		return false
	}
	if u.layout == .Oplat && format != .Rgba8 && format != .Rgba16f {
		add_error(c, pos, .Oplat_Image_Format, name, a = IMAGE_FORMAT_NAMES[format])
		return false
	}
	if u.layout != .Oplat && !readonly && !writeonly && (format == .Rgba8 || format == .Rgba16f || format == .Rgba32f) {
		add_error(c, pos, .Image_RW_Format, name, a = IMAGE_FORMAT_NAMES[format])
		return false
	}
	t^ = with_image_qual(t^, format, readonly, writeonly)
	return true
}

// Orders storage buffers and storage images as SDL_GPU binds them: readonly
// first (in declaration order), then read-write / writeonly (in declaration
// order), updating each symbol's index to match.
@(private)
order_compute_resources :: proc(c: ^Checker) {
	u := c.u
	if len(c.buffers) > 0 {
		bufs := make([dynamic]Sym_Id, 0, len(c.buffers))
		decls := make([dynamic]Buffer_Decl_Id, 0, len(c.buffer_decls))
		for b, i in c.buffers {
			bd := c.buffer_decls[i]
			if u.buffer_decls[bd].readonly {
				append(&bufs, b)
				append(&decls, bd)
			}
		}
		c.num_ro_buffers = len(bufs)
		for b, i in c.buffers {
			bd := c.buffer_decls[i]
			if !u.buffer_decls[bd].readonly {
				append(&bufs, b)
				append(&decls, bd)
			}
		}
		for b, i in bufs {
			u.syms[b].index = i
		}
		c.buffers = bufs
		c.buffer_decls = decls
	}
	if len(c.images) > 0 {
		imgs := make([dynamic]Sym_Id, 0, len(c.images))
		for im in c.images {
			if image_readonly(sym_type(u, im)) {
				append(&imgs, im)
			}
		}
		c.num_ro_images = len(imgs)
		for im in c.images {
			if !image_readonly(sym_type(u, im)) {
				append(&imgs, im)
			}
		}
		for im, i in imgs {
			u.syms[im].index = i
		}
		c.images = imgs
	}
}

// The buffer or oplat push pointer `id` reads when indexed (`words` or `inst.words`), or 0.
@(private)
buffer_ref :: proc(c: ^Checker, id: Expr_Id) -> Sym_Id {
	u := c.u
	e := u.exprs[id]
	name, member := e.name, ""
	if e.kind == .Field && u.exprs[e.a].kind == .Ident {
		name, member = u.exprs[e.a].name, e.name
	} else if e.kind != .Ident {
		return 0
	}
	s := lookup(c, name)
	if s == 0 {
		return 0
	}
	if u.syms[s].storage == .Push_Block && member != "" {
		for fs in c.push_fields {
			if u.syms[fs].name == member && u.syms[fs].storage == .Push_Ptr {
				return fs
			}
		}
		return 0
	}
	if u.syms[s].storage == .Push_Ptr && member == "" && c.push.instance == "" {
		return s
	}
	if u.syms[s].storage != .Buffer {
		return 0
	}
	instance := u.buffer_decls[c.buffer_decls[u.syms[s].index]].instance
	if (member == "") != (instance == "") || (member != "" && member != u.vars[u.syms[s].decl].name) {
		return 0
	}
	return s
}

@(private)
declare_global :: proc(c: ^Checker, v: Var_Id) {
	u := c.u
	d := u.vars[v]
	t := resolve_type(c, d.spec, d.array_size, d.unsized)
	if is_error(t) {
		return
	}
	s := Symbol{name = d.name, pos = d.pos, is_const = d.is_const, decl = v}
	if d.is_shared {
		if u.dialect != .GLSL || u.stage != .Compute {
			add_error(c, d.pos, .Compute_Only, "shared")
			return
		}
		if d.init != 0 {
			add_error(c, d.pos, .Shared_Initializer, d.name)
			return
		}
		size, align, layout_ok := shared_type_layout(u, t)
		if !layout_ok {
			tname := fmt.tprintf("%s[]", tn(c, elem_type(t))) if t.array < 0 else tn(c, t)
			add_error(c, d.pos, .Shared_Type, d.name, a = tname)
			return
		}
		c.shared_bytes = round_up(c.shared_bytes, align) + size
		if c.shared_bytes > MAX_SHARED_BYTES {
			add_error(c, d.pos, .Shared_Size_Max, d.name, n = i64(c.shared_bytes), m = MAX_SHARED_BYTES)
			return
		}
		s.storage = .Shared
		s.type = intern(u, t)
		id := add_sym(c, s)
		u.vars[v].sym = id
		append(&c.shared_vars, id)
		declare(c, id)
		return
	}
	if d.io != .None {
		declare_stage_var(c, v, t)
		return
	}
	if d.is_uniform {
		if is_handle(t) {
			add_error(c, d.pos, .Handle_Not_Push, d.name, a = tn(c, t))
			return
		}
		if contains_handle(u, t) {
			add_error(c, d.pos, .Handle_Struct_Copy, a = tn(c, t))
			return
		}
		if u.layout == .Oplat {
			if c.has_push_top {
				if t.base == .Sampler || t.base == .Image || !is_prelude_src(d.pos.src) {
					what := "sampler" if t.base == .Sampler else ("image" if t.base == .Image else "uniform")
					add_error(c, d.pos, .Push_Mixed_Decl, d.name, a = what)
					return
				}
			} else {
				if t.base == .Image {
					add_error(c, d.pos, .Oplat_Unsupported_Resource, a = "image")
					return
				}
			}
		}
		if d.init != 0 {
			add_error(c, d.pos, .Uniform_Initializer)
		}
		// Code written for other hosts declares the inputs it reads
		// (`uniform vec3 iResolution;`): the same declaration is the input.
		for in_ in c.rules.inputs {
			if INPUTS[in_].name != d.name {
				continue
			}
			if INPUTS[in_].type != t {
				add_error(c, d.pos, .Input_Redeclared, d.name, a = tn(c, INPUTS[in_].type))
				return
			}
			u.vars[v].sym = c.input_syms[in_]
			return
		}
		if t.base == .Sampler {
			if t.array != 0 {
				add_error(c, d.pos, .Sampler_Array, a = tn(c, t))
				return
			}
			if t == T_SAMPLER_ARRAY && c.rules.header {
				add_error(c, d.pos, .Header_Sampler_Array, a = tn(c, t), b = tn(c, T_SAMPLER))
				return
			}
			// Samplers and children take channel slots in declaration order,
			// after the iChannelN the source names: the inputs' rows hold
			// a header's channel sizes, so it has CHANNEL_COUNT.
			count := CHANNEL_COUNT if c.rules.header else SAMPLER_COUNT
			slot := -1
			for ch in 0 ..< count {
				if c.channels[ch] == 0 && ch not_in c.named_channels {
					slot = ch
					break
				}
			}
			if slot < 0 {
				add_error(c, d.pos, .Too_Many_Channels, a = tn(c, T_SAMPLER), n = i64(count))
				return
			}
			s.type = intern(u, t)
			s.storage = .Channel
			s.index = slot
			id := add_sym(c, s)
			c.channels[slot] = id
			u.vars[v].sym = id
			declare(c, id)
			return
		}
		if t.base == .Image {
			if !validate_image_type(c, d.pos, d.name, &t, d.format, d.readonly, d.writeonly, d.bad_layout) {
				return
			}
			if len(c.images) >= IMAGE_COUNT {
				add_error(c, d.pos, .Too_Many_Images, n = IMAGE_COUNT)
				return
			}
			s.type = intern(u, t)
			s.storage = .Storage_Image
			s.is_const = true
			s.index = len(c.images)
			id := add_sym(c, s)
			append(&c.images, id)
			u.vars[v].sym = id
			declare(c, id)
			return
		}
		if t.base == .Struct || t.array < 0 {
			add_error(c, d.pos, .Uniform_Kind, d.name)
			return
		}
		if in_, is_input := uniform_input(d.name); is_input && INPUTS[in_].type == t && c.rules.binds_inputs {
			if c.input_syms[in_] != 0 && c.u.syms[c.input_syms[in_]].decl != 0 {
				add_error(c, d.pos, .Already_Declared, d.name)
				return
			}
			s.type = intern(u, t)
			s.storage = .Builtin_Uniform
			s.index = input_offset(in_, u.layout)
			s.is_const = true
			id := add_sym(c, s)
			c.input_syms[in_] = id
			c.inputs_used += {in_}
			u.vars[v].sym = id
			declare(c, id)
			return
		}
		align, size := std140(t)
		s.type = intern(u, t)
		s.storage = .Uniform
		// Without the inputs header, only used uniforms are laid out, once
		// all are checked (check).
		s.index = -1
		if c.rules.header {
			s.index = round_up(c.next_offset, align)
			c.next_offset = s.index + size
		}
		id := add_sym(c, s)
		u.vars[v].sym = id
		append(&c.uniforms, id)
		declare(c, id)
		return
	}
	if t.base == .Sampler {
		add_error(c, d.pos, .Sampler_Not_Uniform, a = tn(c, T_SAMPLER))
		return
	}
	if is_handle(t) {
		add_error(c, d.pos, .Handle_Not_Push, d.name, a = tn(c, t))
		return
	}
	if contains_handle(u, t) {
		add_error(c, d.pos, .Handle_Struct_Copy, a = tn(c, t))
		return
	}
	if t.base == .Image {
		bname := image_base_name(t)
		if .Storage_Images not_in u.features {
			add_error(c, d.pos, missing_feature(u.profile, u.stage, .Storage_Images), bname)
		} else {
			add_error(c, d.pos, .Image_Not_Uniform if bname[0] == 'i' else .Sampler_Not_Uniform, a = bname)
		}
		return
	}
	s.storage = .Global
	check_init(c, v, &t)
	if d.init == 0 && d.is_const {
		add_error(c, d.pos, .Const_Needs_Init, d.name)
	}
	if t.array < 0 {
		add_error(c, d.pos, .Unsized_Needs_Init, d.name)
		return
	}
	s.type = intern(u, t)
	if d.is_const && (t == T_INT || t == T_UINT || t == T_BOOL) {
		s.const_bits, s.const_ok = fold_bits(c, u.vars[v].init)
	}
	id := add_sym(c, s)
	u.vars[v].sym = id
	append(&c.globals, id)
	declare(c, id)
}

// ---- functions -----------------------------------------------------------------------

@(private)
resolve_func_decl :: proc(c: ^Checker, fd_id: Func_Decl_Id) -> Func_Id {
	if int(fd_id) < len(c.resolved_decls) && c.resolved_decls[fd_id] != 0 {
		return Func_Id(c.resolved_decls[fd_id]) if c.resolved_decls[fd_id] > 0 else 0
	}
	u := c.u
	fd := u.func_decls[fd_id]
	ret := resolve_type(c, fd.ret)
	if ret.base == .Sampler || ret.base == .Image || is_handle(ret) {
		a := image_base_name(ret) if ret.base == .Image else tn(c, ret)
		add_error(c, fd.pos, .Opaque_Return, a = a)
		ret = T_ERROR
	} else if contains_handle(u, ret) {
		add_error(c, fd.pos, .Handle_Struct_Copy, a = tn(c, ret))
		ret = T_ERROR
	}
	params := make([dynamic]Func_Param, context.temp_allocator)
	for pi in fd.params.start ..< fd.params.start + fd.params.count {
		prm := u.params[pi]
		t := resolve_type(c, prm.spec, prm.array_size)
		if t.base == .Sampler && .Sampler_Params not_in c.u.features {
			add_error(c, prm.pos, missing_feature(c.u.profile, c.u.stage, .Sampler_Params))
		}
		if is_handle(t) {
			pname := prm.name if prm.name != "" else tn(c, elem_type(t))
			if t.array != 0 {
				add_error(c, prm.pos, .Sampler_Array, a = tn(c, elem_type(t)))
				t = T_ERROR
			} else if prm.qual != .In {
				add_error(c, prm.pos, .Handle_Out_Param, pname, a = "out" if prm.qual == .Out else "inout")
			} else if prm.readonly || prm.writeonly {
				add_error(c, prm.pos, .Push_Unsupported_Field, pname, a = tn(c, t))
			}
		} else if contains_handle(u, t) {
			add_error(c, prm.pos, .Handle_Struct_Copy, a = tn(c, t))
			t = T_ERROR
		}
		if t.base == .Image {
			pname := prm.name if prm.name != "" else image_base_name(t)
			switch {
			case .Storage_Images not_in u.features:
				add_error(c, prm.pos, missing_feature(u.profile, u.stage, .Storage_Images), image_base_name(t))
				t = T_ERROR
			case t.array != 0:
				add_error(c, prm.pos, .Sampler_Array, a = image_base_name(t))
				t = T_ERROR
			case prm.readonly && prm.writeonly:
				add_error(c, prm.pos, .Readonly_Writeonly, pname)
				t = T_ERROR
			case:
				if prm.qual != .In {
					add_error(c, prm.pos, .Image_Out_Param, pname, a = "out" if prm.qual == .Out else "inout")
				}
				t = with_image_qual(t, .None, prm.readonly, prm.writeonly)
			}
		}
		append(&params, Func_Param{prm.name, intern(u, t), prm.qual, 0})
	}
	if is_error(ret) {
		if int(fd_id) < len(c.resolved_decls) {
			c.resolved_decls[fd_id] = -1
		}
		return 0
	}
	rid := intern(u, ret)
	l := c.by_name[fd.name]
	for f in l {
		ps := fparams(u, f)
		if len(ps) != len(params) {
			continue
		}
		same := true
		for p, i in ps {
			if p.type != params[i].type {
				same = false
			}
		}
		if !same {
			continue
		}
		if u.funcs[f].decl == fd_id {
			if int(fd_id) < len(c.resolved_decls) {
				c.resolved_decls[fd_id] = i32(f)
			}
			return f
		}
		if u.funcs[f].ret != rid {
			add_error(c, fd.pos, .Return_Type_Redeclared, fd.name)
			if int(fd_id) < len(c.resolved_decls) {
				c.resolved_decls[fd_id] = -1
			}
			return 0
		}
		if fd.body != 0 {
			if u.funcs[f].defined {
				dp := u.func_decls[u.funcs[f].decl].pos
				add_error(c, fd.pos, .Already_Defined_At, fd.name, n = i64(dp.line), m = i64(dp.col))
				if int(fd_id) < len(c.resolved_decls) {
					c.resolved_decls[fd_id] = -1
				}
				return 0
			}
			// The definition's parameter names win over the prototype's.
			u.funcs[f].decl = fd_id
			for p, i in params {
				ps[i].name = p.name
			}
		}
		if int(fd_id) < len(c.resolved_decls) {
			c.resolved_decls[fd_id] = i32(f)
		}
		return f
	}
	f := Func_Id(len(u.funcs))
	append(&u.funcs, Func{name = fd.name, ret = rid, params = {u32(len(u.func_params)), u32(len(params))}, decl = fd_id})
	append(&u.func_params, ..params[:])
	append(&l, f)
	c.by_name[fd.name] = l
	if int(fd_id) < len(c.resolved_decls) {
		c.resolved_decls[fd_id] = i32(f)
	}
	return f
}

// Propagates storage-image formats from call-site arguments to image parameters
// across user calls, diagnosing conflicting formats passed to the same parameter.
@(private)
infer_image_param_formats :: proc(c: ^Checker) {
	u := c.u
	if len(c.images) == 0 && u.stage != .Compute {
		return
	}
	reported := make(map[u32]bool, context.temp_allocator)
	for {
		changed := false
		for e in u.exprs {
			if e.kind != .Call || e.call != .User || e.func == 0 {
				continue
			}
			fn := u.funcs[e.func]
			ps := fparams(u, e.func)
			args := list(u, e.args)
			if len(args) != len(ps) {
				continue
			}
			for &p, i in ps {
				pt := ty(u, p.type)
				if pt.base != .Image {
					continue
				}
				arg_id := Expr_Id(args[i])
				arg_fmt := image_format_of(expr_type(u, arg_id))
				if arg_fmt == .None {
					continue
				}
				cur_fmt := image_format_of(pt)
				if cur_fmt == .None {
					nt := intern(u, with_image_qual(pt, arg_fmt, image_readonly(pt), image_writeonly(pt)))
					p.type = nt
					if p.sym != 0 {
						u.syms[p.sym].type = nt
						for &ex in u.exprs {
							if ex.kind == .Ident && ex.sym == p.sym {
								ex.type = nt
							}
						}
					}
					changed = true
				} else if cur_fmt != arg_fmt {
					pidx := fn.params.start + u32(i)
					if !reported[pidx] {
						reported[pidx] = true
						pname := p.name if p.name != "" else image_base_name(pt)
						add_error(c, u.exprs[arg_id].pos, .Image_Param_Format, pname, a = fn.name, b = IMAGE_FORMAT_NAMES[cur_fmt], c = IMAGE_FORMAT_NAMES[arg_fmt])
					}
				}
			}
		}
		if !changed {
			break
		}
	}
}

// Resolves not-yet-seen declarations of `name`, so calls may precede
// definitions.
@(private)
resolve_pending :: proc(c: ^Checker, name: string) {
	decls, ok := c.pending[name]
	if !ok {
		return
	}
	delete_key(&c.pending, name)
	for fd in decls {
		resolve_func_decl(c, fd)
	}
}

@(private)
check_body :: proc(c: ^Checker, f: Func_Id, fd_id: Func_Decl_Id) {
	u := c.u
	u.funcs[f].defined = true
	u.funcs[f].decl = fd_id
	c.cur_func = f
	defer c.cur_func = 0
	push_scope(c)
	defer pop_scope(c)
	fd := u.func_decls[fd_id]
	for &p, i in fparams(u, f) {
		if p.name == "" {
			continue
		}
		prm := u.params[int(fd.params.start) + i]
		s := Symbol{name = p.name, type = p.type, storage = .Param, qual = p.qual, pos = prm.pos, is_const = prm.is_const || is_handle(ty(u, p.type))}
		p.sym = add_sym(c, s)
		declare(c, p.sym)
	}
	body := u.stmts[fd.body].body
	for k in 0 ..< body.count {
		check_stmt(c, Stmt_Id(u.ids[body.start + k]))
	}
}

// Callees before callers, from `entry` and the global initializers;
// recursion is an error.
@(private)
order_functions :: proc(c: ^Checker, entry: Func_Id) -> [dynamic]Func_Id {
	u := c.u
	order := make([dynamic]Func_Id)
	State :: enum u8 {
		New,
		Active,
		Done,
	}
	Walk :: struct {
		c:     ^Checker,
		state: []State,
		stack: [dynamic]Func_Id,
		order: ^[dynamic]Func_Id,
	}
	w := Walk{c, make([]State, len(u.funcs), context.temp_allocator), make([dynamic]Func_Id, context.temp_allocator), &order}
	visit :: proc(w: ^Walk, f: Func_Id) -> bool {
		u := w.c.u
		switch w.state[f] {
		case .Done:
			return true
		case .Active:
			b := strings.builder_make(u.allocator)
			started := false
			for g in w.stack {
				if g == f {started = true}
				if started {
					fmt.sbprintf(&b, "%s -> ", u.funcs[g].name)
				}
			}
			strings.write_string(&b, u.funcs[f].name)
			add_error(w.c, u.func_decls[u.funcs[f].decl].pos, .Recursion, a = strings.to_string(b))
			return false
		case .New:
		}
		if !u.funcs[f].defined {
			add_error(w.c, u.func_decls[u.funcs[f].decl].pos, .Never_Defined, u.funcs[f].name)
			w.state[f] = .Done
			return false
		}
		w.state[f] = .Active
		append(&w.stack, f)
		ok := true
		for edge in u.calls {
			if edge[0] == f {
				if !visit(w, edge[1]) {
					ok = false
					break
				}
				if u.funcs[edge[1]].writes_state {
					u.funcs[f].writes_state = true
				}
			}
		}
		pop(&w.stack)
		w.state[f] = .Done
		append(w.order, f)
		return ok
	}
	for edge in u.calls {
		if edge[0] == 0 {
			visit(&w, edge[1])
		}
	}
	visit(&w, entry)
	return order
}

// ---- statements ----------------------------------------------------------------------

@(private)
check_stmt :: proc(c: ^Checker, id: Stmt_Id) {
	u := c.u
	if id == 0 {
		return
	}
	s := u.stmts[id]
	switch s.kind {
	case .Empty:
	case .Block:
		push_scope(c)
		for k in 0 ..< s.body.count {
			check_stmt(c, Stmt_Id(u.ids[s.body.start + k]))
		}
		pop_scope(c)
	case .Decl:
		for k in 0 ..< s.decls.count {
			check_local(c, Var_Id(u.ids[s.decls.start + k]))
		}
	case .Expr:
		et := check_expr(c, s.expr)
		if !is_error(et) && contains_handle(u, et) && u.exprs[s.expr].kind != .Assign {
			add_error(c, u.exprs[s.expr].pos, .Handle_Struct_Copy, a = tn(c, et))
		}
	case .If:
		check_condition(c, s.expr)
		push_scope(c)
		check_stmt(c, s.then_)
		pop_scope(c)
		push_scope(c)
		check_stmt(c, s.else_)
		pop_scope(c)
	case .For:
		push_scope(c)
		check_stmt(c, s.init)
		if s.expr != 0 {
			check_condition(c, s.expr)
		}
		if s.step != 0 {
			check_expr(c, s.step)
		}
		c.loop_depth += 1
		c.break_depth += 1
		push_scope(c)
		check_stmt(c, s.then_)
		pop_scope(c)
		c.loop_depth -= 1
		c.break_depth -= 1
		pop_scope(c)
	case .While, .Do_While:
		if s.kind == .While {
			check_condition(c, s.expr)
		}
		c.loop_depth += 1
		c.break_depth += 1
		push_scope(c)
		check_stmt(c, s.then_)
		pop_scope(c)
		c.loop_depth -= 1
		c.break_depth -= 1
		if s.kind == .Do_While {
			check_condition(c, s.expr)
		}
	case .Break:
		if c.break_depth == 0 {
			add_error(c, s.pos, .Break_Outside)
		}
	case .Continue:
		if c.loop_depth == 0 {
			add_error(c, s.pos, .Continue_Outside)
		}
	case .Discard:
		if .Discard not_in c.u.features {
			add_error(c, s.pos, missing_feature(c.u.profile, c.u.stage, .Discard), "discard")
		}
	case .Switch:
		check_switch(c, id)
	case .Case, .Default:
		// Labels are checked by their switch (check_switch).
		add_error(c, s.pos, .Case_Outside, "case" if s.kind == .Case else "default")
	case .Return:
		f := u.funcs[c.cur_func]
		ret := ty(u, f.ret)
		if s.expr == 0 {
			if ret != T_VOID {
				add_error(c, s.pos, .Must_Return, f.name, a = tn(c, ret))
			}
			return
		}
		t := check_expr(c, s.expr)
		if ret == T_VOID {
			add_error(c, s.pos, .Returns_Void, f.name)
			return
		}
		if is_error(t) {
			return
		}
		nid, ok := coerce(c, s.expr, ret)
		u.stmts[id].expr = nid
		if !ok {
			add_error(c, u.exprs[s.expr].pos, .Return_Mismatch, f.name, a = tn(c, ret), b = tn(c, t))
		}
	}
}

// A switch on an int or uint: labels are constant, distinct and come first;
// the body is one scope, `break` leaves it and `continue` the loop around.
@(private)
check_switch :: proc(c: ^Checker, id: Stmt_Id) {
	u := c.u
	s := u.stmts[id]
	t := check_expr(c, s.expr)
	if !is_error(t) && t != T_INT && t != T_UINT {
		add_error(c, u.exprs[s.expr].pos, .Switch_Type, a = tn(c, t))
		t = T_ERROR
	}
	values := make([dynamic]i64, context.temp_allocator)
	has_default := false
	push_scope(c)
	c.break_depth += 1
	for k in 0 ..< s.body.count {
		sid := Stmt_Id(u.ids[s.body.start + k])
		st := u.stmts[sid]
		switch st.kind {
		case .Case:
			lt := check_expr(c, st.expr)
			v, ok := const_int(c, st.expr)
			if !ok {
				add_error(c, u.exprs[st.expr].pos, .Case_Constant)
				continue
			}
			if !is_error(t) && lt != t {
				add_error(c, u.exprs[st.expr].pos, .Case_Type, a = tn(c, t), b = tn(c, lt))
				continue
			}
			for prev in values {
				if prev == v {
					add_error(c, st.pos, .Case_Duplicate, n = v)
				}
			}
			append(&values, v)
			u.stmts[sid].value = v
		case .Default:
			if has_default {
				add_error(c, st.pos, .Default_Duplicate)
			}
			has_default = true
		case .Empty, .Block, .Decl, .Expr, .If, .For, .While, .Do_While, .Break, .Continue, .Return, .Discard, .Switch:
			if k == 0 {
				add_error(c, st.pos, .Statement_Before_Case)
			}
			check_stmt(c, sid)
		}
	}
	c.break_depth -= 1
	pop_scope(c)
}

@(private)
check_condition :: proc(c: ^Checker, e: Expr_Id) {
	t := check_expr(c, e)
	if !is_error(t) && t != T_BOOL {
		add_error(c, c.u.exprs[e].pos, .Condition_Type, a = tn(c, t))
	}
}

@(private)
check_local :: proc(c: ^Checker, v: Var_Id) {
	u := c.u
	d := u.vars[v]
	t := resolve_type(c, d.spec, d.array_size, d.unsized)
	if is_error(t) {
		return
	}
	if t.base == .Sampler {
		add_error(c, d.pos, .Sampler_Not_Uniform, a = tn(c, T_SAMPLER))
		return
	}
	if is_handle(t) {
		add_error(c, d.pos, .Handle_Not_Push, d.name, a = tn(c, t))
		return
	}
	if contains_handle(u, t) {
		add_error(c, d.pos, .Handle_Struct_Copy, a = tn(c, t))
		return
	}
	if t.base == .Image {
		bname := image_base_name(t)
		if .Storage_Images not_in u.features {
			add_error(c, d.pos, missing_feature(u.profile, u.stage, .Storage_Images), bname)
		} else {
			add_error(c, d.pos, .Image_Not_Uniform if bname[0] == 'i' else .Sampler_Not_Uniform, a = bname)
		}
		return
	}
	check_init(c, v, &t)
	if d.init == 0 && d.is_const {
		add_error(c, d.pos, .Const_Needs_Init, d.name)
	}
	if t.array < 0 {
		add_error(c, d.pos, .Unsized_Needs_Init, d.name)
		return
	}
	s := Symbol{name = d.name, type = intern(u, t), storage = .Local, pos = d.pos, is_const = d.is_const, decl = v}
	if d.is_const && (t == T_INT || t == T_UINT || t == T_BOOL) {
		s.const_bits, s.const_ok = fold_bits(c, u.vars[v].init)
	}
	id := add_sym(c, s)
	u.vars[v].sym = id
	declare(c, id)
}

// ---- conversions ---------------------------------------------------------------------

// Implicit conversions: int -> uint -> float (same shape), and read-write
// storage images passed to readonly/writeonly image parameters.
@(private)
can_convert :: proc(from, to: Type) -> bool {
	if from == to {
		return true
	}
	if from.base == .Image && to.base == .Image {
		return from.rows == to.rows && from.array == to.array &&
			(image_format_of(to) == .None || image_format_of(from) == image_format_of(to)) &&
			(!image_readonly(from) || image_readonly(to)) &&
			(!image_writeonly(from) || image_writeonly(to))
	}
	if from.rows != to.rows || from.cols != to.cols || from.array != to.array || from.base == .Struct || to.base == .Struct {
		return false
	}
	#partial switch from.base {
	case .Int:
		return to.base == .Uint || to.base == .Float
	case .Uint:
		return to.base == .Float
	}
	return false
}

// `e` converted implicitly to `to` (a new expression when needed).
@(private)
coerce :: proc(c: ^Checker, e: Expr_Id, to: Type) -> (Expr_Id, bool) {
	from := expr_type(c.u, e)
	if from == to {
		return e, true
	}
	if !can_convert(from, to) {
		return e, false
	}
	if from.base == .Image {
		return e, true
	}
	return make_convert(c, e, to), true
}

// A conversion of `e` to `to`; literals fold.
@(private)
make_convert :: proc(c: ^Checker, e: Expr_Id, to: Type) -> Expr_Id {
	u := c.u
	src := u.exprs[e]
	nid := Expr_Id(len(u.exprs))
	if (src.kind == .Int_Lit || src.kind == .Uint_Lit) && is_scalar(to) {
		lit := src
		#partial switch to.base {
		case .Float:
			v := f64(i32(src.value)) if src.kind == .Int_Lit else f64(u32(src.value))
			lit.kind = .Float_Lit
			lit.value = transmute(u64)v
		case .Uint:
			lit.kind = .Uint_Lit
		case .Int:
			lit.kind = .Int_Lit
		}
		lit.type = intern(u, to)
		append(&u.exprs, lit)
		return nid
	}
	append(&u.exprs, Expr{kind = .Convert, pos = src.pos, a = e, type = intern(u, to)})
	return nid
}

// Converts two operands to a common base (int -> uint -> float).
@(private)
unify_bases :: proc(c: ^Checker, a, b: ^Expr_Id) -> bool {
	ta, tb := expr_type(c.u, a^), expr_type(c.u, b^)
	if ta.base == tb.base {
		return true
	}
	if !is_numeric_base(ta.base) || !is_numeric_base(tb.base) {
		return false
	}
	rank :: proc(b: Base) -> int {
		#partial switch b {
		case .Int:
			return 0
		case .Uint:
			return 1
		}
		return 2
	}
	if rank(ta.base) < rank(tb.base) {
		a^ = make_convert(c, a^, with_base(ta, tb.base))
	} else {
		b^ = make_convert(c, b^, with_base(tb, ta.base))
	}
	return true
}

// ---- constants -----------------------------------------------------------------------

// Evaluates a constant scalar int, uint or bool expression in its own 32-bit
// GLSL ES 3.10 type (two's-complement wrap for int, unsigned for uint; shifts
// outside 0..31 and division by zero are undefined and do not fold).
@(private)
fold_bits :: proc(c: ^Checker, id: Expr_Id) -> (u32, bool) {
	u := c.u
	if id == 0 {
		return 0, false
	}
	e := u.exprs[id]
	t := ty(u, e.type)
	if t != T_INT && t != T_UINT && t != T_BOOL {
		return 0, false
	}
	#partial switch e.kind {
	case .Int_Lit, .Uint_Lit, .Bool_Lit:
		return u32(e.value), true
	case .Ident:
		s := e.sym if e.sym != 0 else lookup(c, e.name)
		if s != 0 && u.syms[s].const_ok {
			return u.syms[s].const_bits, true
		}
	case .Unary:
		v, ok := fold_bits(c, e.a)
		if !ok {
			return 0, false
		}
		#partial switch e.op {
		case .Plus:
			return v, true
		case .Minus:
			return 0 - v, true
		case .Tilde:
			return ~v, true
		case .Bang:
			return u32(v == 0), true
		}
	case .Binary:
		a, aok := fold_bits(c, e.a)
		b, bok := fold_bits(c, e.b)
		if !aok || !bok {
			return 0, false
		}
		ta := expr_type(u, e.a)
		#partial switch e.op {
		case .Plus:
			return a + b, true
		case .Minus:
			return a - b, true
		case .Star:
			return a * b, true
		case .Slash:
			if b == 0 {
				return 0, false
			}
			if ta == T_UINT {
				return a / b, true
			}
			sa, sb := i32(a), i32(b)
			return a if sa == min(i32) && sb == -1 else u32(sa / sb), true
		case .Percent:
			if b == 0 {
				return 0, false
			}
			if ta == T_UINT {
				return a % b, true
			}
			sa, sb := i32(a), i32(b)
			return 0 if sb == -1 else u32(sa % sb), true
		case .Shl:
			return (a << b if b < 32 else 0), b < 32
		case .Shr:
			if b >= 32 {
				return 0, false
			}
			return a >> b if ta == T_UINT else u32(i32(a) >> b), true
		case .Amp:
			return a & b, true
		case .Pipe:
			return a | b, true
		case .Caret:
			return a ~ b, true
		case .Eq_Eq:
			return u32(a == b), true
		case .Not_Eq:
			return u32(a != b), true
		case .Lt:
			return u32(a < b) if ta == T_UINT else u32(i32(a) < i32(b)), true
		case .Lt_Eq:
			return u32(a <= b) if ta == T_UINT else u32(i32(a) <= i32(b)), true
		case .Gt:
			return u32(a > b) if ta == T_UINT else u32(i32(a) > i32(b)), true
		case .Gt_Eq:
			return u32(a >= b) if ta == T_UINT else u32(i32(a) >= i32(b)), true
		case .And_And:
			return u32(a != 0 && b != 0), true
		case .Or_Or:
			return u32(a != 0 || b != 0), true
		case .Xor_Xor:
			return u32((a != 0) != (b != 0)), true
		}
	case .Ternary:
		cond, cok := fold_bits(c, e.a)
		a, aok := fold_bits(c, e.b)
		b, bok := fold_bits(c, e.c)
		if cok && aok && bok {
			return a if cond != 0 else b, true
		}
	case .Length:
		at := expr_type(u, e.a)
		if is_array(at) {
			return u32(at.array), true
		}
		if is_matrix(at) {
			return u32(at.cols), true
		}
		if is_vector(at) {
			return u32(at.rows), true
		}
	case .Call:
		if e.call == .Constructor && e.args.count == 1 {
			if v, ok := fold_bits(c, Expr_Id(list(u, e.args)[0])); ok {
				return u32(v != 0) if t == T_BOOL else v, true
			}
		}
	case .Convert:
		return fold_bits(c, e.a)
	case .Field:
		if e.swizzle_len == 1 && u.exprs[e.a].kind == .Ident {
			bs := u.exprs[e.a].sym
			if bs != 0 && u.syms[bs].storage == .Work_Group_Size && c.has_workgroup && e.swizzle[0] < 3 {
				return u32(c.local_size[e.swizzle[0]]), true
			}
		}
	case .Index:
		if u.exprs[e.a].kind == .Ident {
			bs := u.exprs[e.a].sym
			if bs != 0 && u.syms[bs].storage == .Work_Group_Size && c.has_workgroup {
				if ix, ok := const_int(c, e.b); ok && ix >= 0 && ix < 3 {
					return u32(c.local_size[ix]), true
				}
			}
		}
	}
	return 0, false
}

@(private)
const_int :: proc(c: ^Checker, id: Expr_Id) -> (i64, bool) {
	t := expr_type(c.u, id)
	if t != T_INT && t != T_UINT {
		return 0, false
	}
	bits, ok := fold_bits(c, id)
	if !ok {
		return 0, false
	}
	return i64(bits) if t == T_UINT else i64(i32(bits)), true
}

// ---- expressions ---------------------------------------------------------------------

@(private)
check_expr :: proc(c: ^Checker, id: Expr_Id) -> Type {
	if id == 0 {
		return T_ERROR
	}
	t := check_expr_inner(c, id)
	c.u.exprs[id].type = intern(c.u, t)
	return t
}

@(private)
check_expr_inner :: proc(c: ^Checker, id: Expr_Id) -> Type {
	u := c.u
	e := u.exprs[id]
	switch e.kind {
	case .None:
		return T_ERROR
	case .Buffer_Load:
		// Made by checking a[b] (below).
		return sym_type(u, e.sym)
	case .Int_Lit:
		return T_INT
	case .Uint_Lit:
		return T_UINT
	case .Float_Lit:
		return T_FLOAT
	case .Bool_Lit:
		return T_BOOL
	case .Convert:
		return ty(u, e.type)
	case .Ident:
		s := lookup(c, e.name)
		if s == 0 {
			if _, is_func := c.by_name[e.name]; is_func || builtin_from_name(e.name) != .None {
				add_error(c, e.pos, .Is_Function, e.name)
			} else if u.dialect == .GLSL && .Compute_Ids not_in u.features && (e.name == "gl_GlobalInvocationID" || e.name == "gl_LocalInvocationID" || e.name == "gl_WorkGroupID" || e.name == "gl_NumWorkGroups" || e.name == "gl_LocalInvocationIndex" || e.name == "gl_WorkGroupSize") {
				add_error(c, e.pos, missing_feature(u.profile, u.stage, .Compute_Ids), e.name)
			} else if u.stage == .Compute && (e.name == "gl_FragCoord" || e.name == "gl_FrontFacing" || e.name == "gl_SampleMask") {
				add_error(c, e.pos, .Fragment_Only, e.name)
			} else if u.stage == .Compute && (e.name == "gl_Position" || e.name == "gl_VertexID" || e.name == "gl_InstanceID") {
				add_error(c, e.pos, .Vertex_Only, e.name)
			} else {
				add_error(c, e.pos, .Undeclared, e.name)
			}
			return T_ERROR
		}
		if u.syms[s].storage == .Work_Group_Size && !c.has_workgroup {
			add_error(c, e.pos, .Work_Group_Size_Before_Decl)
			return T_ERROR
		}
		if u.syms[s].storage == .Buffer {
			member := u.vars[u.syms[s].decl].name
			instance := u.buffer_decls[c.buffer_decls[u.syms[s].index]].instance
			add_error(c, e.pos, .Buffer_Use, fmt.tprintf("%s.%s", instance, member) if instance != "" else member)
			return T_ERROR
		}
		if u.syms[s].storage == .Push_Ptr {
			add_error(c, e.pos, .Buffer_Use, fmt.tprintf("%s.%s", c.push.instance, u.syms[s].name) if c.push.instance != "" else u.syms[s].name)
			return T_ERROR
		}
		if u.syms[s].storage == .Push_Block {
			add_error(c, e.pos, .Push_Block_Use, u.syms[s].name)
			return T_ERROR
		}
		u.exprs[id].sym = s
		use_input(c, s)
		bit_array.set(&c.used, int(s))
		return sym_type(u, s)
	case .Comma:
		check_expr(c, e.a)
		return check_expr(c, e.b)
	case .Ternary:
		check_condition(c, e.a)
		tb := check_expr(c, e.b)
		tc := check_expr(c, e.c)
		if is_error(tb) || is_error(tc) {
			return T_ERROR
		}
		if tb.base == .Sampler || tb.base == .Image || is_handle(tb) {
			add_error(c, e.pos, .Opaque_Ternary, a = tn(c, tb))
			return T_ERROR
		}
		if contains_handle(u, tb) || contains_handle(u, tc) {
			add_error(c, e.pos, .Handle_Struct_Copy, a = tn(c, tb if contains_handle(u, tb) else tc))
			return T_ERROR
		}
		if tb != tc {
			if nc, ok := coerce(c, e.c, tb); ok {
				u.exprs[id].c = nc
				return tb
			}
			if nb, ok := coerce(c, e.b, tc); ok {
				u.exprs[id].b = nb
				return tc
			}
			add_error(c, e.pos, .Ternary_Mismatch, a = tn(c, tb), b = tn(c, tc))
			return T_ERROR
		}
		return tb
	case .Unary:
		t := check_expr(c, e.a)
		if is_error(t) {
			return t
		}
		#partial switch e.op {
		case .Minus, .Plus:
			if !is_numeric_base(t.base) || is_array(t) {
				add_error(c, e.pos, .Unary_Number, "-" if e.op == .Minus else "+", a = tn(c, t))
				return T_ERROR
			}
		case .Bang:
			if t != T_BOOL {
				add_error(c, e.pos, .Not_Bool, a = tn(c, t))
				return T_ERROR
			}
		case .Tilde:
			if !is_integer_base(t.base) || !is_sv(t) {
				add_error(c, e.pos, .Tilde_Integer, a = tn(c, t))
				return T_ERROR
			}
		}
		return t
	case .Pre_Inc, .Pre_Dec, .Post_Inc, .Post_Dec:
		t := check_expr(c, e.a)
		if is_error(t) {
			return t
		}
		if !is_numeric_base(t.base) || is_array(t) {
			add_error(c, e.pos, .Inc_Number, a = tn(c, t))
			return T_ERROR
		}
		check_lvalue(c, e.a)
		return t
	case .Binary:
		check_expr(c, e.a)
		check_expr(c, e.b)
		a, b := e.a, e.b
		t := check_binary(c, e.op, &a, &b, e.pos)
		u.exprs[id].a = a
		u.exprs[id].b = b
		return t
	case .Assign:
		tl := check_expr(c, e.a)
		tr := check_expr(c, e.b)
		if is_error(tl) || is_error(tr) {
			return T_ERROR
		}
		check_lvalue(c, e.a)
		if e.op == .Eq {
			if bl, _ := target_buffer(u, e.a); bl != 0 {
				u.exprs[bl].value = 1
			}
			nb, ok := coerce(c, e.b, tl)
			u.exprs[id].b = nb
			if !ok {
				add_error(c, e.pos, .Assign_Mismatch, a = tn(c, tr), b = tn(c, tl))
				return T_ERROR
			}
			return tl
		}
		// `a op= b` types as `a op b`, which must have a's type.
		a, b := e.a, e.b
		rt := check_binary(c, compound_op(e.op), &a, &b, e.pos)
		if is_error(rt) {
			return T_ERROR
		}
		u.exprs[id].b = b
		if a != e.a {
			add_error(c, e.pos, .Compound_Changes_Left, token_text(e.op), a = tn(c, tl), b = tn(c, tr))
			return T_ERROR
		}
		if rt != tl {
			add_error(c, e.pos, .Compound_Result, token_text(e.op), a = tn(c, tl), b = tn(c, tr), c = tn(c, rt))
			return T_ERROR
		}
		return tl
	case .Index:
		if b := buffer_ref(c, e.a); b != 0 {
			it := check_expr(c, e.b)
			if is_error(it) {
				return T_ERROR
			}
			if it != T_INT && it != T_UINT {
				add_error(c, u.exprs[e.b].pos, .Index_Type, a = tn(c, it))
				return T_ERROR
			}
			if v, ok := const_int(c, e.b); ok && v < 0 {
				add_error(c, u.exprs[e.b].pos, .Index_Range, a = tn(c, sym_type(u, b)), n = v)
				return T_ERROR
			}
			u.exprs[id].kind = .Buffer_Load
			u.exprs[id].sym = b
			u.exprs[id].a = 0
			bit_array.set(&c.used, int(b))
			return sym_type(u, b)
		}
		t := check_expr(c, e.a)
		it := check_expr(c, e.b)
		if is_error(t) || is_error(it) {
			return T_ERROR
		}
		if it != T_INT && it != T_UINT {
			add_error(c, u.exprs[e.b].pos, .Index_Type, a = tn(c, it))
			return T_ERROR
		}
		limit := 0
		result: Type
		switch {
		case is_array(t):
			limit = int(t.array)
			result = elem_type(t)
		case is_matrix(t):
			limit = int(t.cols)
			result = column_type(t)
		case is_vector(t):
			limit = int(t.rows)
			result = scalar_of(t)
		case:
			add_error(c, e.pos, .Not_Indexable, a = tn(c, t))
			return T_ERROR
		}
		if v, ok := const_int(c, e.b); ok && (v < 0 || v >= i64(limit)) {
			add_error(c, u.exprs[e.b].pos, .Index_Range, a = tn(c, t), n = v)
			return T_ERROR
		}
		return result
	case .Length:
		t := check_expr(c, e.a)
		if is_error(t) {
			return t
		}
		if !is_array(t) && !is_vector(t) && !is_matrix(t) {
			add_error(c, e.pos, .Length_Type, a = tn(c, t))
			return T_ERROR
		}
		return T_INT
	case .Field:
		if u.exprs[e.a].kind == .Ident {
			ps := lookup(c, u.exprs[e.a].name)
			if ps != 0 && u.syms[ps].storage == .Push_Block {
				for fs in c.push_fields {
					if u.syms[fs].name == e.name {
						if u.syms[fs].storage == .Push_Ptr {
							add_error(c, e.pos, .Buffer_Use, fmt.tprintf("%s.%s", c.push.instance, u.syms[fs].name))
							return T_ERROR
						}
						u.exprs[id].kind = .Ident
						u.exprs[id].name = u.syms[fs].name
						u.exprs[id].sym = fs
						u.exprs[id].a = 0
						u.exprs[id].type = u.syms[fs].type
						bit_array.set(&c.used, int(fs))
						return ty(u, u.syms[fs].type)
					}
				}
				add_error(c, e.pos, .No_Field, e.name, a = c.push.name)
				return T_ERROR
			}
		}
		t := check_expr(c, e.a)
		if is_error(t) {
			return t
		}
		if t.base == .Struct && t.array == 0 {
			for f, i in struct_fields(u, t.strukt) {
				if f.name == e.name {
					u.exprs[id].field = i32(i)
					return ty(u, f.type)
				}
			}
			add_error(c, e.pos, .No_Field, e.name, a = tn(c, t))
			return T_ERROR
		}
		if !is_sv(t) {
			add_error(c, e.pos, .No_Field, e.name, a = tn(c, t))
			return T_ERROR
		}
		return check_swizzle(c, id, t)
	case .Call:
		return check_call(c, id)
	}
	return T_ERROR
}

@(private)
token_text :: proc(k: Token_Kind) -> string {
	#partial switch k {
	case .Plus, .Plus_Eq:
		return "+"
	case .Minus, .Minus_Eq:
		return "-"
	case .Star, .Star_Eq:
		return "*"
	case .Slash, .Slash_Eq:
		return "/"
	case .Percent, .Percent_Eq:
		return "%"
	case .Amp, .Amp_Eq:
		return "&"
	case .Pipe, .Pipe_Eq:
		return "|"
	case .Caret, .Caret_Eq:
		return "^"
	case .Shl, .Shl_Eq:
		return "<<"
	case .Shr, .Shr_Eq:
		return ">>"
	case .Eq_Eq:
		return "=="
	case .Not_Eq:
		return "!="
	case .Lt:
		return "<"
	case .Gt:
		return ">"
	case .Lt_Eq:
		return "<="
	case .Gt_Eq:
		return ">="
	case .And_And:
		return "&&"
	case .Or_Or:
		return "||"
	case .Xor_Xor:
		return "^^"
	case .Colon:
		return ":"
	case .Comma:
		return ","
	case .Eq:
		return "="
	case .Semicolon:
		return ";"
	case .L_Paren:
		return "("
	case .R_Paren:
		return ")"
	case .L_Bracket:
		return "["
	case .R_Bracket:
		return "]"
	case .L_Brace:
		return "{"
	case .R_Brace:
		return "}"
	}
	return ""
}

@(private)
compound_op :: proc(k: Token_Kind) -> Token_Kind {
	#partial switch k {
	case .Plus_Eq:
		return .Plus
	case .Minus_Eq:
		return .Minus
	case .Star_Eq:
		return .Star
	case .Slash_Eq:
		return .Slash
	case .Percent_Eq:
		return .Percent
	case .Amp_Eq:
		return .Amp
	case .Pipe_Eq:
		return .Pipe
	case .Caret_Eq:
		return .Caret
	case .Shl_Eq:
		return .Shl
	case .Shr_Eq:
		return .Shr
	}
	return .Invalid
}

// Types `a op b`, converting the operands (through the pointers) as needed.
@(private)
check_binary :: proc(c: ^Checker, op: Token_Kind, a, b: ^Expr_Id, pos: Pos) -> Type {
	u := c.u
	ta, tb := expr_type(u, a^), expr_type(u, b^)
	if is_error(ta) || is_error(tb) {
		return T_ERROR
	}
	bad :: proc(c: ^Checker, op: Token_Kind, ta, tb: Type, pos: Pos) -> Type {
		add_error(c, pos, .Binary_Undefined, token_text(op), a = tn(c, ta), b = tn(c, tb))
		return T_ERROR
	}
	#partial switch op {
	case .And_And, .Or_Or, .Xor_Xor:
		if ta != T_BOOL || tb != T_BOOL {
			return bad(c, op, ta, tb, pos)
		}
		return T_BOOL
	case .Eq_Eq, .Not_Eq:
		if ta != tb && !unify_bases(c, a, b) {
			return bad(c, op, ta, tb, pos)
		}
		ta, tb = expr_type(u, a^), expr_type(u, b^)
		if ta != tb {
			return bad(c, op, ta, tb, pos)
		}
		if ta.base == .Struct || is_array(ta) || ta.base == .Sampler || ta.base == .Image || is_handle(ta) {
			code := Error_Code.Handle_Struct_Copy if contains_handle(u, ta) && !is_handle(ta) else .Compare_Unsupported
			add_error(c, pos, code, a = tn(c, ta))
			return T_ERROR
		}
		return T_BOOL
	case .Lt, .Gt, .Lt_Eq, .Gt_Eq:
		if !is_scalar(ta) || !is_scalar(tb) || !is_numeric_base(ta.base) || !is_numeric_base(tb.base) {
			if is_vector(ta) || is_vector(tb) {
				add_error(c, pos, .Compare_Vectors, token_text(op))
				return T_ERROR
			}
			return bad(c, op, ta, tb, pos)
		}
		unify_bases(c, a, b)
		return T_BOOL
	case .Amp, .Pipe, .Caret, .Percent, .Shl, .Shr:
		if !is_integer_base(ta.base) || !is_integer_base(tb.base) || !is_sv(ta) || !is_sv(tb) {
			return bad(c, op, ta, tb, pos)
		}
		if op == .Shl || op == .Shr {
			if is_vector(tb) && (is_scalar(ta) || tb.rows != ta.rows) {
				return bad(c, op, ta, tb, pos)
			}
			return ta
		}
		unify_bases(c, a, b)
		return shape_result(c, op, expr_type(u, a^), expr_type(u, b^), pos)
	case .Plus, .Minus, .Star, .Slash:
		if !is_numeric_base(ta.base) || !is_numeric_base(tb.base) || is_array(ta) || is_array(tb) {
			return bad(c, op, ta, tb, pos)
		}
		unify_bases(c, a, b)
		ta, tb = expr_type(u, a^), expr_type(u, b^)
		if is_matrix(ta) || is_matrix(tb) {
			if ta.base != .Float || tb.base != .Float {
				return bad(c, op, ta, tb, pos)
			}
			if op == .Star {
				switch {
				case is_matrix(ta) && is_matrix(tb):
					if ta.cols != tb.rows {
						return bad(c, op, ta, tb, pos)
					}
					return mat_type(int(tb.cols), int(ta.rows))
				case is_matrix(ta) && is_vector(tb):
					if ta.cols != tb.rows {
						return bad(c, op, ta, tb, pos)
					}
					return vec_type(.Float, int(ta.rows))
				case is_vector(ta) && is_matrix(tb):
					if ta.rows != tb.rows {
						return bad(c, op, ta, tb, pos)
					}
					return vec_type(.Float, int(tb.cols))
				}
			}
			// Component-wise with a scalar or a matrix of the same size.
			if is_scalar(ta) {
				return tb
			}
			if is_scalar(tb) {
				return ta
			}
			if ta == tb {
				return ta
			}
			return bad(c, op, ta, tb, pos)
		}
		return shape_result(c, op, ta, tb, pos)
	}
	return bad(c, op, ta, tb, pos)
}

// Scalar/vector component-wise result: equal shapes, or a scalar with a
// vector of the same base.
@(private)
shape_result :: proc(c: ^Checker, op: Token_Kind, ta, tb: Type, pos: Pos) -> Type {
	if ta == tb {
		return ta
	}
	if is_scalar(ta) && is_vector(tb) && ta.base == tb.base {
		return tb
	}
	if is_vector(ta) && is_scalar(tb) && ta.base == tb.base {
		return ta
	}
	add_error(c, pos, .Binary_Undefined, token_text(op), a = tn(c, ta), b = tn(c, tb))
	return T_ERROR
}

@(private)
check_swizzle :: proc(c: ^Checker, id: Expr_Id, t: Type) -> Type {
	u := c.u
	e := u.exprs[id]
	sets := [3]string{"xyzw", "rgba", "stpq"}
	n := len(e.name)
	if n == 0 || n > 4 {
		add_error(c, e.pos, .Bad_Swizzle, e.name)
		return T_ERROR
	}
	set := -1
	for s, si in sets {
		if strings.index_byte(s, e.name[0]) >= 0 {
			set = si
		}
	}
	if set < 0 {
		add_error(c, e.pos, .No_Field, e.name, a = tn(c, t))
		return T_ERROR
	}
	sw: [4]u8
	for i in 0 ..< n {
		k := strings.index_byte(sets[set], e.name[i])
		if k < 0 {
			add_error(c, e.pos, .Swizzle_Mixed, e.name)
			return T_ERROR
		}
		if k >= int(t.rows) {
			add_error(c, e.pos, .Swizzle_Range, e.name, a = tn(c, t), n = i64(t.rows))
			return T_ERROR
		}
		sw[i] = u8(k)
	}
	u.exprs[id].swizzle = sw
	u.exprs[id].swizzle_len = u8(n)
	return vec_type(t.base, n) if n > 1 else scalar_of(t)
}

// Reports an error when `e` can not be assigned to.
@(private)
check_lvalue :: proc(c: ^Checker, id: Expr_Id) -> bool {
	u := c.u
	e := u.exprs[id]
	if lt := expr_type(u, id); is_handle(lt) || contains_handle(u, lt) {
		lname := e.name if e.name != "" else tn(c, lt)
		add_error(c, e.pos, .Read_Only, lname)
		return false
	}
	#partial switch e.kind {
	case .Ident:
		if e.sym == 0 {
			return false
		}
		s := u.syms[e.sym]
		switch s.storage {
		case .Uniform, .Builtin_Uniform, .Channel, .Storage_Image, .Stage_In, .Buffer, .Push_Field, .Push_Block, .Push_Ptr, .Push_Texture, .Push_Sampler, .Push_Image:
			add_error(c, e.pos, .Read_Only, s.name)
			return false
		case .Work_Group_Size:
			add_error(c, e.pos, .Is_Const, s.name)
			return false
		case .Stage_Out, .Shared:
			if c.cur_func != 0 {
				u.funcs[c.cur_func].writes_state = true
			}
		case .Local, .Param, .Global:
			if s.is_const && !(c.entry_writes && (e.sym == c.gl_frag_coord || e.sym == c.frag_coord)) {
				add_error(c, e.pos, .Read_Only if is_handle(ty(u, s.type)) else .Is_Const, s.name)
				return false
			}
			if s.storage == .Global && c.cur_func != 0 {
				u.funcs[c.cur_func].writes_state = true
			}
		}
		return true
	case .Index:
		return check_lvalue(c, e.a)
	case .Buffer_Load:
		sym := u.syms[e.sym]
		if sym.storage == .Push_Ptr {
			if sym.readonly {
				add_error(c, e.pos, .Read_Only, sym.name)
				return false
			}
			if c.cur_func != 0 {
				u.funcs[c.cur_func].writes_state = true
			}
			return true
		}
		bd := u.buffer_decls[c.buffer_decls[sym.index]]
		if bd.readonly {
			add_error(c, e.pos, .Read_Only, sym.name)
			return false
		}
		if c.cur_func != 0 {
			u.funcs[c.cur_func].writes_state = true
		}
		return true
	case .Field:
		for i in 0 ..< int(e.swizzle_len) {
			for j in 0 ..< i {
				if e.swizzle[i] == e.swizzle[j] {
					add_error(c, e.pos, .Swizzle_Repeat, e.name)
					return false
				}
			}
		}
		return check_lvalue(c, e.a)
	}
	add_error(c, e.pos, .Not_Assignable)
	return false
}

// ---- calls ---------------------------------------------------------------------------

@(private)
check_call :: proc(c: ^Checker, id: Expr_Id) -> Type {
	u := c.u
	e := u.exprs[id]
	// Checking an argument can grow u.ids (saturate, eval), so slice after.
	for k in 0 ..< len(args_of(u, id)) {
		check_expr(c, args_of(u, id)[k])
	}
	args := args_of(u, id)
	for a in args {
		if is_error(expr_type(u, a)) {
			return T_ERROR
		}
	}
	if e.ctor != 0 {
		return check_constructor(c, id)
	}
	switch e.name {
	case "$eval":
		if .Children not_in c.u.features {
			add_error(c, e.pos, missing_feature(c.u.profile, c.u.stage, .Children))
			return T_ERROR
		}
		return check_eval(c, id)
	case "texture", "textureLod", "textureGrad", "texelFetch", "textureSize", "texture2D":
		if .Samplers not_in c.u.features {
			add_error(c, e.pos, missing_feature(c.u.profile, c.u.stage, .Samplers), e.name)
			return T_ERROR
		}
		if e.name != "texture2D" {
			return check_texture(c, id)
		}
	case "textureProj":
		if u.layout == .Oplat && u.dialect == .GLSL {
			add_error(c, e.pos, .Unsupported_Texture_Call, e.name)
			return T_ERROR
		}
		if .Implicit_Lod not_in c.u.features {
			add_error(c, e.pos, missing_feature(c.u.profile, c.u.stage, .Implicit_Lod), e.name)
			return T_ERROR
		}
	case "textureGather", "textureGatherOffset", "textureGatherOffsets", "textureProjLod", "textureProjGrad", "textureProjOffset", "textureProjLodOffset", "textureProjGradOffset", "textureOffset", "textureLodOffset", "textureGradOffset", "texelFetchOffset", "textureQueryLod", "textureQueryLevels", "shadow2D", "shadow2DProj":
		if u.layout == .Oplat && u.dialect == .GLSL {
			add_error(c, e.pos, .Unsupported_Texture_Call, e.name)
			return T_ERROR
		}
	case "imageLoad", "imageStore", "imageSize":
		if .Storage_Images not_in c.u.features {
			add_error(c, e.pos, missing_feature(c.u.profile, c.u.stage, .Storage_Images), e.name)
			return T_ERROR
		}
		return check_image_op(c, id)
	case "barrier", "memoryBarrier", "memoryBarrierShared", "memoryBarrierBuffer", "memoryBarrierImage", "groupMemoryBarrier":
		if u.dialect == .GLSL {
			resolve_pending(c, e.name)
			if _, has_user := c.by_name[e.name]; has_user {
				if f := pick_overload(c, id, false); f != 0 {
					return finish_user_call(c, id, f)
				}
			}
			return check_barrier_op(c, id)
		}
	case "atomicAdd", "atomicMin", "atomicMax", "atomicAnd", "atomicOr", "atomicXor", "atomicExchange", "atomicCompSwap":
		if u.dialect == .GLSL {
			resolve_pending(c, e.name)
			if _, has_user := c.by_name[e.name]; has_user {
				if f := pick_overload(c, id, false); f != 0 {
					return finish_user_call(c, id, f)
				}
			}
			return check_atomic_op(c, id)
		}
	case "atomic_uint", "atomicCounter", "atomicCounterIncrement", "atomicCounterDecrement", "memoryBarrierAtomicCounter":
		if u.dialect == .GLSL {
			add_error(c, e.pos, .Unsupported_Atomic_Counter, e.name)
			return T_ERROR
		}
	case "imageAtomicAdd", "imageAtomicMin", "imageAtomicMax", "imageAtomicAnd", "imageAtomicOr", "imageAtomicXor", "imageAtomicExchange", "imageAtomicCompSwap":
		if u.dialect == .GLSL {
			add_error(c, e.pos, .Unsupported_Image_Atomic, e.name)
			return T_ERROR
		}
	case "saturate":
		if .Saturate not_in c.u.features {
			break
		}
		resolve_pending(c, e.name)
		if _, has_user := c.by_name[e.name]; has_user {
			break
		}
		// saturate(x) is clamp(x, 0, 1).
		if len(args) != 1 {
			add_error(c, e.pos, .Arg_Count, e.name, n = 1, m = i64(len(args)))
			return T_ERROR
		}
		zero := add_lit(c, 0, e.pos)
		one := add_lit(c, 1, e.pos)
		u.exprs[id].args = push_ids(u, {u32(args[0]), u32(zero), u32(one)})
		u.exprs[id].call = .Builtin
		u.exprs[id].builtin = .Clamp
		return check_builtin(c, id, .Clamp)
	}
	if b := builtin_from_name(e.name); b != .None {
		// A user overload with matching parameters wins over the built-in.
		resolve_pending(c, e.name)
		if _, has_user := c.by_name[e.name]; has_user {
			if f := pick_overload(c, id, false); f != 0 {
				return finish_user_call(c, id, f)
			}
		}
		u.exprs[id].call = .Builtin
		u.exprs[id].builtin = b
		return check_builtin(c, id, b)
	}
	resolve_pending(c, e.name)
	if _, ok := c.by_name[e.name]; !ok {
		add_error(c, e.pos, .Unknown_Function, e.name)
		return T_ERROR
	}
	f := pick_overload(c, id, true)
	if f == 0 {
		return T_ERROR
	}
	return finish_user_call(c, id, f)
}

// A checked float literal.
@(private)
add_lit :: proc(c: ^Checker, v: f64, pos: Pos) -> Expr_Id {
	id := Expr_Id(len(c.u.exprs))
	append(&c.u.exprs, Expr{kind = .Float_Lit, pos = pos, value = transmute(u64)v, type = intern(c.u, T_FLOAT)})
	return id
}

// child.eval(coord) samples a `uniform shader` child at `coord` in the
// child's own pixels; it becomes textureLod(child, coord / size, 0) with the
// child's size from the block (bilinear and clamped, like Skia's image
// shaders without mipmaps).
@(private)
check_eval :: proc(c: ^Checker, id: Expr_Id) -> Type {
	u := c.u
	e := u.exprs[id]
	args := args_of(u, id)
	child := u.exprs[args[0]]
	if child.kind != .Ident || child.sym == 0 || u.syms[child.sym].storage != .Channel {
		add_error(c, e.pos, .Eval_Child, a = tn(c, expr_type(u, args[0])))
		return T_ERROR
	}
	if len(args) != 2 {
		add_error(c, e.pos, .Eval_Args, child.name)
		return T_ERROR
	}
	v2 := vec_type(.Float, 2)
	coord, ok := coerce(c, args[1], v2)
	if !ok {
		add_error(c, u.exprs[args[1]].pos, .Eval_Coord, child.name, a = tn(c, expr_type(u, args[1])))
		return T_ERROR
	}
	res := Expr_Id(len(u.exprs))
	append(&u.exprs, Expr{kind = .Ident, pos = e.pos, name = "$channel_resolution"})
	index := Expr_Id(len(u.exprs))
	append(&u.exprs, Expr{kind = .Int_Lit, pos = e.pos, value = u64(u.syms[child.sym].index)})
	element := Expr_Id(len(u.exprs))
	append(&u.exprs, Expr{kind = .Index, pos = e.pos, a = res, b = index})
	size := Expr_Id(len(u.exprs))
	append(&u.exprs, Expr{kind = .Field, pos = e.pos, a = element, name = "xy"})
	check_expr(c, size)
	uv := Expr_Id(len(u.exprs))
	append(&u.exprs, Expr{kind = .Binary, op = .Slash, pos = e.pos, a = coord, b = size, type = intern(u, v2)})
	// Not inline in the assignment below: add_lit grows u.exprs, and the
	// address of u.exprs[id] is taken before the right-hand side runs.
	lod := add_lit(c, 0, e.pos)
	u.exprs[id].args = push_ids(u, {u32(args[0]), u32(uv), u32(lod)})
	u.exprs[id].call = .Builtin
	u.exprs[id].builtin = .Texture_Lod
	u.exprs[id].name = "eval"
	return check_builtin(c, id, .Texture_Lod)
}

// GLSL's sampling, lowered onto the explicit-lod sample `.eval` uses and,
// for texture() in a fragment shader, the implicit-lod one (the level its
// uv derivatives pick, plus the bias; a vertex shader's samples level 0).
// In Shadertoy code uv (0..1) and texel coordinates start at the bottom
// left and are flipped to the backends' top-left origin as
// uv * (1, -1) + (0, 1), which evaluates uv once (a GLSL fragment shader's
// start at the top left, as Vulkan's do, and are not flipped):
//
//     texture(s, uv [, bias])  ->  sample(s, flip(uv), implicit + bias)
//     textureLod(s, uv, lod)   ->  sample(s, flip(uv), lod)
//     texelFetch(s, p, lod)    ->  fetch(s, flip(p), lod)
//     textureSize(s, lod)      ->  ivec2(size)
//
// texelFetch reads texel p of level lod itself, (0, 0, 0, 0) outside the
// level, the levels or the layers, whatever the sampler; flip(p) is
// (p.x, h - 1 - p.y), h the height of level lod. With the inputs header
// (Shadertoy) `size` is the channel's iChannelResolution.xy, so
// textureSize takes a channel itself rather than a sampler parameter;
// without it (GLSL shaders) it is the image's own size at lod.
// A sampler's coordinate: uv, and the layer of a sampler2DArray.
@(private)
texture_coord :: proc "contextless" (sampler: Type) -> Type {
	return vec_type(.Float, 3 if sampler == T_SAMPLER_ARRAY || sampler == T_TEXTURE_2D_ARRAY else 2)
}

@(private)
check_texture :: proc(c: ^Checker, id: Expr_Id) -> Type {
	u := c.u
	e := u.exprs[id]
	args := args_of(u, id)
	if e.name == "texture" && .Implicit_Lod not_in c.u.features {
		add_error(c, e.pos, missing_feature(c.u.profile, c.u.stage, .Implicit_Lod), e.name)
		return T_ERROR
	}
	if u.layout == .Oplat && u.profile == .Glsl && (len(args) == 0 || expr_type(u, args[0]).base != .Sampler) {
		return check_texture_handles(c, id)
	}
	want := 3 if e.name == "textureLod" || e.name == "texelFetch" else (4 if e.name == "textureGrad" else 2)
	if len(args) != want && !(e.name == "texture" && len(args) == 3) {
		add_error(c, e.pos, .Arg_Count, e.name, n = i64(want), m = i64(len(args)))
		return T_ERROR
	}
	st := expr_type(u, args[0])
	if st.base != .Sampler {
		add_error(c, u.exprs[args[0]].pos, .Texture_Sampler, e.name, a = tn(c, st))
		return T_ERROR
	}
	v2 := vec_type(.Float, 2)
	iv2 := vec_type(.Int, 2)
	// A checked `vec2(x, y)` of literals.
	vec2_lit :: proc(c: ^Checker, x, y: f64, pos: Pos) -> Expr_Id {
		u := c.u
		spec := Spec_Id(len(u.specs))
		append(&u.specs, Type_Spec{pos = pos, name = "vec2" if u.dialect == .GLSL else "float2"})
		lx := Expr_Id(len(u.exprs))
		append(&u.exprs, Expr{kind = .Float_Lit, pos = pos, value = transmute(u64)x})
		ly := Expr_Id(len(u.exprs))
		append(&u.exprs, Expr{kind = .Float_Lit, pos = pos, value = transmute(u64)y})
		args := push_ids(u, {u32(lx), u32(ly)})
		id := Expr_Id(len(u.exprs))
		append(&u.exprs, Expr{kind = .Call, pos = pos, ctor = spec, name = u.specs[spec].name, args = args})
		check_expr(c, id)
		return id
	}
	binary :: proc(c: ^Checker, op: Token_Kind, a, b: Expr_Id, t: Type) -> Expr_Id {
		id := Expr_Id(len(c.u.exprs))
		append(&c.u.exprs, Expr{kind = .Binary, op = op, pos = c.u.exprs[a].pos, a = a, b = b, type = intern(c.u, t)})
		return id
	}
	// With the inputs header, iChannelResolution[n].xy of `sampler`'s channel.
	channel_size :: proc(c: ^Checker, e: Expr, sampler: Expr_Id) -> (Expr_Id, bool) {
		u := c.u
		s := u.exprs[sampler]
		if s.kind != .Ident || s.sym == 0 || u.syms[s.sym].storage != .Channel {
			add_error(c, s.pos, .Texture_Channel, e.name)
			return 0, false
		}
		res := Expr_Id(len(u.exprs))
		append(&u.exprs, Expr{kind = .Ident, pos = e.pos, name = "$channel_resolution"})
		index := Expr_Id(len(u.exprs))
		append(&u.exprs, Expr{kind = .Int_Lit, pos = e.pos, value = u64(u.syms[s.sym].index)})
		element := Expr_Id(len(u.exprs))
		append(&u.exprs, Expr{kind = .Index, pos = e.pos, a = res, b = index})
		size := Expr_Id(len(u.exprs))
		append(&u.exprs, Expr{kind = .Field, pos = e.pos, a = element, name = "xy"})
		check_expr(c, size)
		return size, true
	}

	if e.name == "textureSize" {
		if lt := expr_type(u, args[1]); lt != T_INT && lt != T_UINT {
			return no_overload(c, e, args)
		}
		if !c.rules.header {
			u.exprs[id].call = .Builtin
			return check_builtin(c, id, .Texture_Size)
		}
		size, ok := channel_size(c, e, args[0])
		if !ok {
			return T_ERROR
		}
		spec := Spec_Id(len(u.specs))
		append(&u.specs, Type_Spec{pos = e.pos, name = "ivec2"})
		ctor_args := push_ids(u, {u32(size)})
		u.exprs[id].ctor = spec
		u.exprs[id].args = ctor_args
		return check_constructor(c, id)
	}
	// Building nodes below grows u.ids, which `args` points into.
	sampler := args[0]
	lod := args[2] if len(args) == 3 else 0
	uv: Expr_Id
	if e.name == "textureGrad" {
		// The level is the derivatives': no bias, no flip (only their
		// lengths matter).
		ok, dok, eok: bool
		ddx, ddy := args[2], args[3]
		uv, ok = coerce(c, args[1], texture_coord(st))
		ddx, dok = coerce(c, ddx, v2)
		ddy, eok = coerce(c, ddy, v2)
		if !ok || !dok || !eok {
			return no_overload(c, e, args)
		}
		if c.rules.flip_y {
			assert(st == T_SAMPLER)
			scale := vec2_lit(c, 1, -1, e.pos)
			offset := vec2_lit(c, 0, 1, e.pos)
			uv = binary(c, .Plus, binary(c, .Star, uv, scale, v2), offset, v2)
		}
		u.exprs[id].args = push_ids(u, {u32(sampler), u32(uv), u32(ddx), u32(ddy)})
		u.exprs[id].call = .Builtin
		return check_builtin(c, id, .Texture_Grad)
	}
	if e.name == "texelFetch" {
		// A sampler2DArray's takes ivec3 (its layer in z), outside the
		// inputs header's profiles (whose channels are sampler2Ds).
		if st != T_SAMPLER && (st != T_SAMPLER_ARRAY || c.rules.header) {
			return no_overload(c, e, args)
		}
		p, ok := coerce(c, args[1], vec_type(.Int, 3) if st == T_SAMPLER_ARRAY else iv2)
		if !ok || !is_integer_base(expr_type(u, args[2]).base) || !is_scalar(expr_type(u, args[2])) {
			return no_overload(c, e, args)
		}
		u.exprs[id].args = push_ids(u, {u32(sampler), u32(p), u32(lod)})
		u.exprs[id].call = .Builtin
		u.exprs[id].builtin = .Texel_Fetch
		return vec_type(.Float, 4)
	}
	ok: bool
	uv, ok = coerce(c, args[1], texture_coord(st))
	if !ok || (len(args) == 3 && !is_scalar(expr_type(u, args[2]))) {
		return no_overload(c, e, args)
	}
	if c.rules.flip_y {
		// Only the header profiles flip, and their channels are 2D.
		assert(st == T_SAMPLER)
		scale := vec2_lit(c, 1, -1, e.pos)
		offset := vec2_lit(c, 0, 1, e.pos)
		uv = binary(c, .Plus, binary(c, .Star, uv, scale, v2), offset, v2)
	}
	if lod == 0 {
		lod = add_lit(c, 0, e.pos)
	}
	// texture()'s lod is a bias on the level its derivatives pick, in the
	// stages that have them.
	b := Builtin.Texture if e.name == "texture" && .Derivatives in c.u.features else Builtin.Texture_Lod
	sample_args := push_ids(u, {u32(sampler), u32(uv), u32(lod)})
	u.exprs[id].args = sample_args
	u.exprs[id].call = .Builtin
	return check_builtin(c, id, b)
}

@(private)
resolve_pointee_handle :: proc(c: ^Checker, id: Expr_Id) -> (ref: Oplat_Handle_Ref, ok: bool, is_dynamic: bool) {
	u := c.u
	cur := id
	off := 0
	saw_dynamic := false
	for {
		e := u.exprs[cur]
		#partial switch e.kind {
		case .Ident:
			if e.sym == 0 || off != 0 {
				return {}, false, false
			}
			st := u.syms[e.sym].storage
			if st == .Push_Texture || st == .Push_Sampler {
				ref = {sym = e.sym, offset = i32(u.syms[e.sym].index)}
				c.oplat_handle_exprs[id] = ref
				return ref, true, false
			}
			if st == .Param {
				ref = {sym = e.sym, offset = -1}
				c.oplat_handle_exprs[id] = ref
				return ref, true, false
			}
			return {}, false, false
		case .Field:
			if e.swizzle_len != 0 {
				return {}, false, false
			}
			bt := expr_type(u, e.a)
			if bt.base != .Struct || bt.array != 0 {
				return {}, false, false
			}
			off += odin_field_offset(u, bt.strukt, e.field)
			cur = e.a
		case .Index:
			bt := expr_type(u, e.a)
			stride := odin_array_stride(u, bt)
			if val, ck := const_int(c, e.b); ck {
				off += int(val) * stride
			} else {
				saw_dynamic = true
			}
			cur = e.a
		case .Buffer_Load:
			if e.sym == 0 || u.syms[e.sym].storage != .Push_Ptr {
				return {}, false, false
			}
			if saw_dynamic {
				return {}, false, true
			}
			val, ck := const_int(c, e.b)
			if !ck {
				return {}, false, true
			}
			sz, _, lok := odin_layout(u, sym_type(u, e.sym))
			if !lok {
				return {}, false, false
			}
			off += int(val) * sz
			ref = {ptr_sym = e.sym, offset = i32(off)}
			c.oplat_handle_exprs[id] = ref
			return ref, true, false
		case:
			return {}, false, false
		}
	}
}

@(private)
check_texture_handles :: proc(c: ^Checker, id: Expr_Id) -> Type {
	u := c.u
	e := u.exprs[id]
	args := args_of(u, id)
	want := 4 if e.name == "textureLod" else (5 if e.name == "textureGrad" else (2 if e.name == "textureSize" else 3))
	if len(args) != want && !(e.name == "texture" && len(args) == 4) {
		add_error(c, e.pos, .Arg_Count, e.name, n = i64(want), m = i64(len(args)))
		return T_ERROR
	}
	tt := expr_type(u, args[0])
	tex_e := u.exprs[args[0]]
	if tt.base != .Texture {
		add_error(c, tex_e.pos, .Texture_Handle, e.name, a = tn(c, tt))
		return T_ERROR
	}
	if _, ok_t, dyn_t := resolve_pointee_handle(c, args[0]); dyn_t {
		add_error(c, tex_e.pos, .Handle_Dynamic_Index, a = tn(c, tt))
		return T_ERROR
	} else if !ok_t {
		add_error(c, tex_e.pos, .Texture_Handle, e.name, a = tn(c, tt))
		return T_ERROR
	}
	v2 := vec_type(.Float, 2)
	iv2 := vec_type(.Int, 2)
	tex := args[0]
	if e.name == "textureSize" {
		if lt := expr_type(u, args[1]); lt != T_INT && lt != T_UINT {
			return no_overload(c, e, args)
		}
		u.exprs[id].call = .Builtin
		u.exprs[id].builtin = .Texture_Size
		return vec_type(.Int, 3 if tt == T_TEXTURE_2D_ARRAY else 2)
	}
	if e.name == "texelFetch" {
		p, ok := coerce(c, args[1], vec_type(.Int, 3) if tt == T_TEXTURE_2D_ARRAY else iv2)
		lt := expr_type(u, args[2])
		if !ok || !is_integer_base(lt.base) || !is_scalar(lt) {
			return no_overload(c, e, args)
		}
		u.exprs[id].args = push_ids(u, {u32(tex), u32(p), u32(args[2])})
		u.exprs[id].call = .Builtin
		u.exprs[id].builtin = .Texel_Fetch
		return vec_type(.Float, 4)
	}
	st := expr_type(u, args[1])
	smp_e := u.exprs[args[1]]
	if st != T_SAMPLER_HANDLE {
		add_error(c, smp_e.pos, .Sampler_Handle, e.name, a = tn(c, st))
		return T_ERROR
	}
	if _, ok_s, dyn_s := resolve_pointee_handle(c, args[1]); dyn_s {
		add_error(c, smp_e.pos, .Handle_Dynamic_Index, a = tn(c, st))
		return T_ERROR
	} else if !ok_s {
		add_error(c, smp_e.pos, .Sampler_Handle, e.name, a = tn(c, st))
		return T_ERROR
	}
	smp := args[1]
	if e.name == "textureGrad" {
		uv, ok := coerce(c, args[2], texture_coord(tt))
		ddx, dok := coerce(c, args[3], v2)
		ddy, eok := coerce(c, args[4], v2)
		if !ok || !dok || !eok {
			return no_overload(c, e, args)
		}
		u.exprs[id].args = push_ids(u, {u32(tex), u32(smp), u32(uv), u32(ddx), u32(ddy)})
		u.exprs[id].call = .Builtin
		u.exprs[id].builtin = .Texture_Grad
		return vec_type(.Float, 4)
	}
	uv, ok := coerce(c, args[2], texture_coord(tt))
	if !ok {
		return no_overload(c, e, args)
	}
	lod := Expr_Id(0)
	if len(args) == 4 {
		lt := expr_type(u, args[3])
		if !is_scalar(lt) {
			return no_overload(c, e, args)
		}
		lconv, lok := coerce(c, args[3], T_FLOAT)
		if !lok {
			return no_overload(c, e, args)
		}
		lod = lconv
	} else {
		lod = add_lit(c, 0, e.pos)
	}
	b := Builtin.Texture if e.name == "texture" && .Derivatives in c.u.features else Builtin.Texture_Lod
	u.exprs[id].args = push_ids(u, {u32(tex), u32(smp), u32(uv), u32(lod)})
	u.exprs[id].call = .Builtin
	u.exprs[id].builtin = b
	return vec_type(.Float, 4)
}

@(private)
check_image_op :: proc(c: ^Checker, id: Expr_Id) -> Type {
	u := c.u
	e := u.exprs[id]
	args := args_of(u, id)
	want := 1 if e.name == "imageSize" else (2 if e.name == "imageLoad" else 3)
	if len(args) != want {
		add_error(c, e.pos, .Arg_Count, e.name, n = i64(want), m = i64(len(args)))
		return T_ERROR
	}
	it := expr_type(u, args[0])
	if it.base != .Image {
		return no_overload(c, e, args)
	}
	img_name := u.exprs[args[0]].name if u.exprs[args[0]].kind == .Ident else image_base_name(it)
	if e.name == "imageSize" {
		u.exprs[id].call = .Builtin
		u.exprs[id].builtin = .Image_Size
		return vec_type(.Int, 2)
	}
	coord, cok := coerce(c, args[1], vec_type(.Int, 2))
	if !cok {
		return no_overload(c, e, args)
	}
	args[1] = coord
	texel := vec_type(image_texel_base(it), 4)
	if e.name == "imageLoad" {
		if image_writeonly(it) {
			add_error(c, e.pos, .Write_Only, img_name)
			return T_ERROR
		}
		u.exprs[id].call = .Builtin
		u.exprs[id].builtin = .Image_Load
		return texel
	}
	if expr_type(u, args[2]) != texel {
		return no_overload(c, e, args)
	}
	if image_readonly(it) {
		add_error(c, e.pos, .Read_Only, img_name)
		return T_ERROR
	}
	if c.cur_func != 0 {
		u.funcs[c.cur_func].writes_state = true
	}
	u.exprs[id].call = .Builtin
	u.exprs[id].builtin = .Image_Store
	return T_VOID
}

@(private)
check_barrier_op :: proc(c: ^Checker, id: Expr_Id) -> Type {
	u := c.u
	e := u.exprs[id]
	args := args_of(u, id)
	b: Builtin
	compute_only := false
	switch e.name {
	case "barrier":
		b, compute_only = .Barrier, true
	case "memoryBarrier":
		b = .Memory_Barrier
	case "memoryBarrierShared":
		b, compute_only = .Memory_Barrier_Shared, true
	case "memoryBarrierBuffer":
		b = .Memory_Barrier_Buffer
	case "memoryBarrierImage":
		b = .Memory_Barrier_Image
	case "groupMemoryBarrier":
		b, compute_only = .Group_Memory_Barrier, true
	}
	if compute_only && u.stage != .Compute {
		add_error(c, e.pos, .Compute_Only, e.name)
		return T_ERROR
	}
	if !compute_only && .Storage_Buffers not_in u.features {
		add_error(c, e.pos, .Compute_Only, e.name)
		return T_ERROR
	}
	if len(args) != 0 {
		add_error(c, e.pos, .Arg_Count, e.name, n = 0, m = i64(len(args)))
		return T_ERROR
	}
	if c.cur_func != 0 {
		u.funcs[c.cur_func].writes_state = true
	}
	u.exprs[id].call = .Builtin
	u.exprs[id].builtin = b
	return T_VOID
}

@(private)
check_atomic_op :: proc(c: ^Checker, id: Expr_Id) -> Type {
	u := c.u
	e := u.exprs[id]
	args := args_of(u, id)
	b: Builtin
	switch e.name {
	case "atomicAdd":
		b = .Atomic_Add
	case "atomicMin":
		b = .Atomic_Min
	case "atomicMax":
		b = .Atomic_Max
	case "atomicAnd":
		b = .Atomic_And
	case "atomicOr":
		b = .Atomic_Or
	case "atomicXor":
		b = .Atomic_Xor
	case "atomicExchange":
		b = .Atomic_Exchange
	case "atomicCompSwap":
		b = .Atomic_Comp_Swap
	}
	want := 3 if b == .Atomic_Comp_Swap else 2
	if len(args) != want {
		add_error(c, e.pos, .Arg_Count, e.name, n = i64(want), m = i64(len(args)))
		return T_ERROR
	}
	t0 := expr_type(u, args[0])
	if t0 != T_INT && t0 != T_UINT {
		return no_overload(c, e, args)
	}
	for k in 1 ..< want {
		if expr_type(u, args[k]) != t0 {
			return no_overload(c, e, args)
		}
	}
	cur := args[0]
	for u.exprs[cur].kind == .Index || u.exprs[cur].kind == .Field {
		ce := u.exprs[cur]
		if ce.kind == .Field {
			for i in 0 ..< int(ce.swizzle_len) {
				for j in 0 ..< i {
					if ce.swizzle[i] == ce.swizzle[j] {
						add_error(c, ce.pos, .Swizzle_Repeat, ce.name)
						return T_ERROR
					}
				}
			}
		}
		cur = ce.a
	}
	re := u.exprs[cur]
	switch {
	case re.kind == .Ident && re.sym != 0 && u.syms[re.sym].storage == .Shared:
	case re.kind == .Buffer_Load && re.sym != 0:
		sym := u.syms[re.sym]
		if sym.storage == .Push_Ptr {
			if sym.readonly {
				add_error(c, e.pos, .Read_Only, sym.name)
				return T_ERROR
			}
			if sym.writeonly {
				u.exprs[cur].value = 1
				add_error(c, e.pos, .Write_Only, sym.name)
				return T_ERROR
			}
		} else {
			bd := u.buffer_decls[c.buffer_decls[sym.index]]
			if bd.readonly {
				add_error(c, e.pos, .Read_Only, sym.name)
				return T_ERROR
			}
			if bd.writeonly {
				u.exprs[cur].value = 1
				add_error(c, e.pos, .Write_Only, sym.name)
				return T_ERROR
			}
		}
	case:
		add_error(c, e.pos, .Atomic_Target, e.name)
		return T_ERROR
	}
	if c.cur_func != 0 {
		u.funcs[c.cur_func].writes_state = true
	}
	u.exprs[id].call = .Builtin
	u.exprs[id].builtin = b
	return t0
}

@(private)
pick_overload :: proc(c: ^Checker, id: Expr_Id, report: bool) -> Func_Id {
	u := c.u
	e := u.exprs[id]
	args := args_of(u, id)
	exact: Func_Id
	loose := make([dynamic]Func_Id, context.temp_allocator)
	for f in c.by_name[e.name] {
		ps := fparams(u, f)
		if len(ps) != len(args) {
			continue
		}
		is_exact, is_loose := true, true
		for p, i in ps {
			at := expr_type(u, args[i])
			pt := ty(u, p.type)
			same_img := at.base == .Image && pt.base == .Image && at.rows == pt.rows && at.array == pt.array && image_readonly(at) == image_readonly(pt) && image_writeonly(at) == image_writeonly(pt)
			if at != pt && !same_img {
				is_exact = false
				if p.qual != .In || !can_convert(at, pt) {
					is_loose = false
				}
			}
		}
		if is_exact {
			exact = f
		} else if is_loose {
			append(&loose, f)
		}
	}
	if exact != 0 {
		return exact
	}
	if len(loose) == 1 {
		return loose[0]
	}
	if !report {
		return 0
	}
	b := strings.builder_make(u.allocator)
	for a, i in args {
		if i > 0 {strings.write_string(&b, ", ")}
		strings.write_string(&b, tn(c, expr_type(u, a)))
	}
	if len(loose) > 1 {
		add_error(c, e.pos, .Ambiguous_Call, e.name, a = strings.to_string(b))
	} else {
		add_error(c, e.pos, .No_Overload, e.name, a = strings.to_string(b))
	}
	return 0
}

@(private)
finish_user_call :: proc(c: ^Checker, id: Expr_Id, f: Func_Id) -> Type {
	u := c.u
	u.exprs[id].call = .User
	u.exprs[id].func = f
	args := args_of(u, id)
	for p, i in fparams(u, f) {
		pt := ty(u, p.type)
		if p.qual != .In {
			if expr_type(u, args[i]) != pt {
				add_error(c, u.exprs[args[i]].pos, .Out_Arg_Type, a = tn(c, pt))
			}
			check_lvalue(c, args[i])
			if p.qual == .Out {
				if bl, _ := target_buffer(u, args[i]); bl != 0 {
					u.exprs[bl].value = 1
				}
			}
		} else {
			if is_handle(pt) {
				at := expr_type(u, args[i])
				code := Error_Code.Texture_Handle if pt.base == .Texture else .Sampler_Handle
				if at != pt {
					add_error(c, u.exprs[args[i]].pos, code, u.funcs[f].name, a = tn(c, at))
				} else if _, ok_h, dyn_h := resolve_pointee_handle(c, args[i]); dyn_h {
					add_error(c, u.exprs[args[i]].pos, .Handle_Dynamic_Index, a = tn(c, at))
				} else if !ok_h {
					add_error(c, u.exprs[args[i]].pos, code, u.funcs[f].name, a = tn(c, at))
				}
			}
			args[i], _ = coerce(c, args[i], pt)
		}
	}
	append(&u.calls, [2]Func_Id{c.cur_func, f})
	return ty(u, u.funcs[f].ret)
}

@(private)
check_constructor :: proc(c: ^Checker, id: Expr_Id) -> Type {
	u := c.u
	e := u.exprs[id]
	u.exprs[id].call = .Constructor
	args := args_of(u, id)
	t := resolve_type(c, e.ctor)
	if is_error(t) {
		return t
	}
	if t.base == .Void || t.base == .Sampler || t.base == .Image || is_handle(t) {
		add_error(c, e.pos, .Not_Constructible, e.name)
		return T_ERROR
	}
	if contains_handle(u, t) {
		add_error(c, e.pos, .Handle_Struct_Copy, a = tn(c, t))
		return T_ERROR
	}
	if t.array != 0 {
		elem := elem_type(t)
		if t.array > 0 && int(t.array) != len(args) {
			add_error(c, e.pos, .Array_Ctor_Count, a = tn(c, t), n = i64(t.array), m = i64(len(args)))
			return T_ERROR
		}
		for &a in args {
			na, ok := coerce(c, a, elem)
			if !ok {
				add_error(c, u.exprs[a].pos, .Array_Element_Type, a = tn(c, elem), b = tn(c, expr_type(u, a)))
				return T_ERROR
			}
			a = na
		}
		t.array = i32(len(args))
		return t
	}
	if t.base == .Struct {
		fields := struct_fields(u, t.strukt)
		if len(fields) != len(args) {
			add_error(c, e.pos, .Struct_Ctor_Count, a = tn(c, t), n = i64(len(fields)), m = i64(len(args)))
			return T_ERROR
		}
		for &a, i in args {
			ft := ty(u, fields[i].type)
			na, ok := coerce(c, a, ft)
			if !ok {
				add_error(c, u.exprs[a].pos, .Struct_Field_Type, fields[i].name, a = tn(c, t), b = tn(c, ft), c = tn(c, expr_type(u, a)))
				return T_ERROR
			}
			a = na
		}
		return t
	}
	if len(args) == 0 {
		add_error(c, e.pos, .Ctor_No_Args, a = tn(c, t))
		return T_ERROR
	}
	for a in args {
		at := expr_type(u, a)
		if !is_sv(at) && !is_matrix(at) {
			add_error(c, u.exprs[a].pos, .Ctor_Arg_Type, a = tn(c, at), b = tn(c, t))
			return T_ERROR
		}
	}
	if len(args) == 1 {
		a := expr_type(u, args[0])
		if is_scalar(t) || is_scalar(a) || (is_matrix(t) && is_matrix(a)) {
			return t
		}
		if is_vector(t) && is_vector(a) && a.rows < t.rows {
			add_error(c, e.pos, .Ctor_Too_Few, a = tn(c, a), b = tn(c, t))
			return T_ERROR
		}
		if is_matrix(t) && !is_matrix(a) {
			add_error(c, e.pos, .Ctor_Matrix_Args, a = tn(c, t))
			return T_ERROR
		}
		return t
	}
	need := int(t.rows) * max(int(t.cols), 1)
	have := 0
	for a in args {
		if have >= need {
			add_error(c, u.exprs[a].pos, .Ctor_Too_Many, a = tn(c, t))
			return T_ERROR
		}
		have += component_count(u, expr_type(u, a))
	}
	if have < need {
		add_error(c, e.pos, .Ctor_Components, a = tn(c, t), n = i64(need), m = i64(have))
		return T_ERROR
	}
	return t
}

@(private)
check_builtin :: proc(c: ^Checker, id: Expr_Id, b: Builtin) -> Type {
	u := c.u
	e := u.exprs[id]
	args := args_of(u, id)
	n := len(args)
	b := b
	// Variants chosen by the arguments: atan(y, x) and mix(x, y, bvec).
	if b == .Atan && n == 2 {
		b = .Atan2
	}
	if n != int(BUILTINS[b].argc) {
		add_error(c, e.pos, .Arg_Count, e.name, n = i64(BUILTINS[b].argc), m = i64(n))
		return no_overload(c, e, args)
	}
	if b == .Mix && expr_type(u, args[2]).base == .Bool {
		b = .Mix_Bool
	}
	u.exprs[id].builtin = b
	info := BUILTINS[b]
	for f in info.needs - c.u.features {
		add_error(c, e.pos, missing_feature(c.u.profile, c.u.stage, f), e.name)
		return T_ERROR
	}
	if !builtin_args_ok(c, info, args) {
		return no_overload(c, e, args)
	}
	t0, last := expr_type(u, args[0]), expr_type(u, args[n - 1])
	switch info.result {
	case .First:
		return t0
	case .Last:
		return last
	case .Float:
		return T_FLOAT
	case .Bool:
		return T_BOOL
	case .Vec4:
		return vec_type(.Float, 4)
	case .Bool_Shape:
		return with_base(t0, .Bool)
	case .Int_Shape:
		return with_base(t0, .Int)
	case .Uint_Shape:
		return with_base(t0, .Uint)
	case .Float_Shape:
		return with_base(t0, .Float)
	case .Outer:
		return mat_type(int(last.rows), int(t0.rows))
	case .Transposed:
		return mat_type(int(t0.rows), int(t0.cols))
	case .Image_Size:
		return vec_type(.Int, 3 if t0 == T_SAMPLER_ARRAY else 2)
	}
	return T_ERROR
}

// The uniforms the source uses, laid out std140 from the block's start in
// declaration order; the others are left out of the block.
@(private)
layout_used_uniforms :: proc(c: ^Checker) {
	u := c.u
	used := make([dynamic]Sym_Id)
	for id in c.uniforms {
		if !bit_array.get(&c.used, int(id)) {
			continue
		}
		align, size := std140(sym_type(u, id))
		u.syms[id].index = round_up(c.next_offset, align)
		c.next_offset = u.syms[id].index + size
		append(&used, id)
	}
	c.uniforms = used
}

// Collects all static (texture, sampler) pairs (for push-handle or pointee-handle shaders) or
// active fixed-rule channel slots (for Shadertoy / SkSL) in the call graph.
@(private)
collect_oplat_channels :: proc(c: ^Checker, entry: Func_Id) -> []Oplat_Channel {
	u := c.u
	fixed := c.push.fixed_rule
	pairs := make([dynamic]Oplat_Channel, context.temp_allocator)
	pair_set := make(map[[2]Oplat_Handle_Ref]int, context.temp_allocator)
	fixed_used: [SAMPLER_COUNT]bool
	fixed_sampled: [SAMPLER_COUNT]bool
	too_many := false

	resolve_sym :: proc(sym: Sym_Id, env: ^map[Sym_Id]Sym_Id) -> Sym_Id {
		if sym == 0 {
			return 0
		}
		if mapped, ok := env[sym]; ok {
			return mapped
		}
		return sym
	}

	resolve_handle_arg :: proc(c: ^Checker, arg: Expr_Id, h_env: ^map[Sym_Id]Oplat_Handle_Ref) -> Oplat_Handle_Ref {
		if arg == 0 {
			return ABSENT_HANDLE_REF
		}
		if ref, ok := c.oplat_handle_exprs[arg]; ok {
			if ref.ptr_sym == 0 && ref.sym != 0 && c.u.syms[ref.sym].storage == .Param {
				if mapped, mk := h_env[ref.sym]; mk {
					return mapped
				}
			}
			return ref
		}
		sym := c.u.exprs[arg].sym
		if sym == 0 {
			return ABSENT_HANDLE_REF
		}
		if mapped, mk := h_env[sym]; mk {
			return mapped
		}
		return {sym = sym, offset = i32(c.u.syms[sym].index)}
	}

	visit_expr :: proc(c: ^Checker, e_id: Expr_Id, env: ^map[Sym_Id]Sym_Id, h_env: ^map[Sym_Id]Oplat_Handle_Ref, fixed: bool, pairs: ^[dynamic]Oplat_Channel, pair_set: ^map[[2]Oplat_Handle_Ref]int, fixed_used, fixed_sampled: ^[SAMPLER_COUNT]bool, too_many: ^bool) {
		if e_id == 0 {
			return
		}
		u := c.u
		ex := u.exprs[e_id]
		visit_expr(c, ex.a, env, h_env, fixed, pairs, pair_set, fixed_used, fixed_sampled, too_many)
		visit_expr(c, ex.b, env, h_env, fixed, pairs, pair_set, fixed_used, fixed_sampled, too_many)
		visit_expr(c, ex.c, env, h_env, fixed, pairs, pair_set, fixed_used, fixed_sampled, too_many)
		for a in list(u, ex.args) {
			visit_expr(c, Expr_Id(a), env, h_env, fixed, pairs, pair_set, fixed_used, fixed_sampled, too_many)
		}
		if ex.kind != .Call {
			return
		}
		if ex.call == .User && ex.func != 0 {
			fn := u.funcs[ex.func]
			ps := fparams(u, ex.func)
			args := args_of(u, e_id)
			child_env := make(map[Sym_Id]Sym_Id, len(ps), context.temp_allocator)
			child_h_env := make(map[Sym_Id]Oplat_Handle_Ref, len(ps), context.temp_allocator)
			for p, i in ps {
				pt := ty(u, p.type)
				if p.sym == 0 || i >= len(args) {
					continue
				}
				if pt.base == .Sampler {
					child_env[p.sym] = resolve_sym(u.exprs[args[i]].sym, env)
				} else if is_handle(pt) {
					child_h_env[p.sym] = resolve_handle_arg(c, args[i], h_env)
				}
			}
			body := u.func_decls[fn.decl].body
			visit_stmt(c, body, &child_env, &child_h_env, fixed, pairs, pair_set, fixed_used, fixed_sampled, too_many)
			return
		}
		if ex.call == .Builtin {
			args := args_of(u, e_id)
			#partial switch ex.builtin {
			case .Texture, .Texture_Lod, .Texture_Grad, .Texel_Fetch, .Texture_Size:
				if fixed {
					ch_sym := resolve_sym(u.exprs[args[0]].sym, env)
					if ch_sym != 0 && u.syms[ch_sym].storage == .Channel {
						ch := u.syms[ch_sym].index
						fixed_used[ch] = true
						if ex.builtin != .Texel_Fetch && ex.builtin != .Texture_Size {
							fixed_sampled[ch] = true
						}
					}
				} else if c.push.present {
					tex_ref := resolve_handle_arg(c, args[0], h_env)
					smp_ref := ABSENT_HANDLE_REF
					if ex.builtin == .Texture || ex.builtin == .Texture_Lod || ex.builtin == .Texture_Grad {
						smp_ref = resolve_handle_arg(c, args[1], h_env)
					}
					key := [2]Oplat_Handle_Ref{tex_ref, smp_ref}
					if _, seen := pair_set[key]; !seen {
						if len(pairs) >= SAMPLER_COUNT {
							if !too_many^ {
								too_many^ = true
								add_error(c, ex.pos, .Too_Many_Channels, a = "texture/sampler pair", n = SAMPLER_COUNT)
							}
							return
						}
						pair_set[key] = len(pairs)
						append(pairs, Oplat_Channel{
							tex     = tex_ref,
							smp     = smp_ref,
							arrayed = expr_type(u, args[0]) == T_TEXTURE_2D_ARRAY,
						})
					}
				}
			}
		}
	}

	visit_stmt :: proc(c: ^Checker, s_id: Stmt_Id, env: ^map[Sym_Id]Sym_Id, h_env: ^map[Sym_Id]Oplat_Handle_Ref, fixed: bool, pairs: ^[dynamic]Oplat_Channel, pair_set: ^map[[2]Oplat_Handle_Ref]int, fixed_used, fixed_sampled: ^[SAMPLER_COUNT]bool, too_many: ^bool) {
		if s_id == 0 {
			return
		}
		u := c.u
		st := u.stmts[s_id]
		for b in list(u, st.body) {
			visit_stmt(c, Stmt_Id(b), env, h_env, fixed, pairs, pair_set, fixed_used, fixed_sampled, too_many)
		}
		for d in list(u, st.decls) {
			visit_expr(c, u.vars[d].init, env, h_env, fixed, pairs, pair_set, fixed_used, fixed_sampled, too_many)
		}
		visit_expr(c, st.expr, env, h_env, fixed, pairs, pair_set, fixed_used, fixed_sampled, too_many)
		visit_stmt(c, st.init, env, h_env, fixed, pairs, pair_set, fixed_used, fixed_sampled, too_many)
		visit_expr(c, st.step, env, h_env, fixed, pairs, pair_set, fixed_used, fixed_sampled, too_many)
		visit_stmt(c, st.then_, env, h_env, fixed, pairs, pair_set, fixed_used, fixed_sampled, too_many)
		visit_stmt(c, st.else_, env, h_env, fixed, pairs, pair_set, fixed_used, fixed_sampled, too_many)
	}

	env := make(map[Sym_Id]Sym_Id, 0, context.temp_allocator)
	h_env := make(map[Sym_Id]Oplat_Handle_Ref, 0, context.temp_allocator)
	visit_stmt(c, u.func_decls[u.funcs[entry].decl].body, &env, &h_env, fixed, &pairs, &pair_set, &fixed_used, &fixed_sampled, &too_many)
	if fixed {
		max_ch := -1
		for ch in 0 ..< SAMPLER_COUNT {
			if fixed_used[ch] {
				max_ch = ch
			}
		}
		if max_ch < 0 {
			return nil
		}
		out := make([]Oplat_Channel, max_ch + 1, u.allocator)
		for ch in 0 ..= max_ch {
			if !fixed_used[ch] {
				out[ch] = {tex = ABSENT_HANDLE_REF, smp = ABSENT_HANDLE_REF}
				continue
			}
			tex_sym := c.push.channel_tex[ch]
			smp_sym := c.push.channel_smp[ch] if fixed_sampled[ch] else Sym_Id(0)
			out[ch] = {
				tex     = {sym = tex_sym, offset = i32(u.syms[tex_sym].index)},
				smp     = {sym = smp_sym, offset = i32(u.syms[smp_sym].index)} if smp_sym != 0 else ABSENT_HANDLE_REF,
				arrayed = ty(u, u.syms[tex_sym].type) == T_TEXTURE_2D_ARRAY,
			}
		}
		return out
	}
	if len(pairs) == 0 {
		return nil
	}
	res := make([]Oplat_Channel, len(pairs), u.allocator)
	copy(res, pairs[:])
	return res
}

// Lays out loose uniforms under Layout.Oplat as `push Oksl_Push { readonly Oksl_Uniforms* u; ... }`.
@(private)
layout_oplat_fixed_rule :: proc(c: ^Checker) {
	u := c.u
	off := ODIN_OFFSET_USER if c.rules.header else 0
	max_align := 4
	record_ok := true
	for id in c.uniforms {
		sym := u.syms[id]
		t := ty(u, sym.type)
		et := elem_type(t)
		if is_matrix(et) {
			if et.base != .Float || et.cols != et.rows || et.cols < 2 || et.cols > 4 {
				add_error(c, sym.pos, .Oplat_Record_Type, sym.name, a = tn(c, t))
				record_ok = false
				continue
			}
		} else if et.base != .Float && et.base != .Int && et.base != .Uint && et.base != .Bool {
			add_error(c, sym.pos, .Oplat_Record_Type, sym.name, a = tn(c, t))
			record_ok = false
			continue
		}
		fsize, falign, fok := odin_layout(u, t)
		if !fok {
			record_ok = false
			continue
		}
		off = round_up(off, falign)
		u.syms[id].index = off
		off += fsize
		max_align = max(max_align, falign)
	}
	if !record_ok {
		return
	}
	fstart := u32(len(u.fields))
	if c.rules.header {
		for in_ in UNIFORM_INPUTS {
			info := INPUTS[in_]
			append(&u.fields, Struct_Field{name = info.name, type = intern(u, info.type)})
		}
	}
	for id in c.uniforms {
		sym := u.syms[id]
		append(&u.fields, Struct_Field{name = sym.name, type = sym.type})
	}
	st_id := i32(len(u.structs))
	append(&u.structs, Struct_Info{name = "Oksl_Uniforms", fields = {start = fstart, count = u32(len(u.fields)) - fstart}})
	rec_size := round_up(off, max_align)
	c.next_offset = rec_size

	u_sym := add_sym(c, Symbol{
		name     = "u",
		type     = intern(u, Type{base = .Struct, strukt = st_id}),
		storage  = .Push_Ptr,
		is_const = true,
		readonly = true,
		pos      = {line = 1, col = 1},
		index    = 0,
	})
	c.push = {
		present       = true,
		fixed_rule    = true,
		record_struct = st_id,
		name          = "Oksl_Push",
		pos           = {line = 1, col = 1},
	}
	append(&c.push_fields, u_sym)
	bit_array.set(&c.used, int(u_sym))

	push_off := GPU_PTR_SIZE
	tex_t := intern(u, T_TEXTURE_2D)
	smp_t := intern(u, T_SAMPLER_HANDLE)
	if u.profile == .Shadertoy {
		for ch in 0 ..< CHANNEL_COUNT {
			tex_sym := add_sym(c, Symbol{
				name     = fmt.aprintf("iChannel%d_tex", ch),
				type     = tex_t,
				storage  = .Push_Texture,
				is_const = true,
				pos      = {line = 1, col = 1},
				index    = push_off,
			})
			smp_sym := add_sym(c, Symbol{
				name     = fmt.aprintf("iChannel%d_smp", ch),
				type     = smp_t,
				storage  = .Push_Sampler,
				is_const = true,
				pos      = {line = 1, col = 1},
				index    = push_off + HANDLE_SIZE,
			})
			c.push.channel_tex[ch] = tex_sym
			c.push.channel_smp[ch] = smp_sym
			append(&c.push_fields, tex_sym, smp_sym)
			push_off += 2 * HANDLE_SIZE
		}
	} else {
		tex_arr_t := intern(u, T_TEXTURE_2D_ARRAY)
		for ch in 0 ..< SAMPLER_COUNT {
			if c.channels[ch] == 0 {
				continue
			}
			ch_sym := u.syms[c.channels[ch]]
			this_tex_t := tex_arr_t if ty(u, ch_sym.type) == T_SAMPLER_ARRAY else tex_t
			tex_sym := add_sym(c, Symbol{
				name     = fmt.aprintf("%s_tex", ch_sym.name),
				type     = this_tex_t,
				storage  = .Push_Texture,
				is_const = true,
				pos      = ch_sym.pos,
				index    = push_off,
			})
			smp_sym := add_sym(c, Symbol{
				name     = fmt.aprintf("%s_smp", ch_sym.name),
				type     = smp_t,
				storage  = .Push_Sampler,
				is_const = true,
				pos      = ch_sym.pos,
				index    = push_off + HANDLE_SIZE,
			})
			c.push.channel_tex[ch] = tex_sym
			c.push.channel_smp[ch] = smp_sym
			append(&c.push_fields, tex_sym, smp_sym)
			push_off += 2 * HANDLE_SIZE
		}
	}
	c.push.align = GPU_PTR_ALIGN
	c.push.size = round_up(push_off, GPU_PTR_ALIGN)
	if c.push.size > PUSH_MAX_BYTES {
		add_error(c, c.push.pos, .Push_Too_Large, c.push.name, n = i64(c.push.size), m = PUSH_MAX_BYTES)
	}
}

// "no overload of f takes (types)", with the arguments' current types.
@(private)
no_overload :: proc(c: ^Checker, e: Expr, args: []Expr_Id) -> Type {
	sb := strings.builder_make(c.u.allocator)
	for a, i in args {
		if i > 0 {strings.write_string(&sb, ", ")}
		strings.write_string(&sb, tn(c, expr_type(c.u, a)))
	}
	add_error(c, e.pos, .No_Overload, e.name, a = strings.to_string(sb))
	return T_ERROR
}

// Checks a built-in call's arguments against its rule, adding the implicit
// conversions it allows.
@(private)
builtin_args_ok :: proc(c: ^Checker, info: Builtin_Info, args: []Expr_Id) -> bool {
	at :: proc(c: ^Checker, args: []Expr_Id, i: int) -> Type {
		return expr_type(c.u, args[i])
	}
	// Numeric (int) arguments convert to float of the same shape.
	to_float :: proc(c: ^Checker, args: []Expr_Id, i: int) -> bool {
		t := expr_type(c.u, args[i])
		if t.base == .Float {
			return true
		}
		if t.base == .Int || t.base == .Uint {
			args[i] = make_convert(c, args[i], with_base(t, .Float))
			return true
		}
		return false
	}
	floats :: proc(c: ^Checker, args: []Expr_Id) -> bool {
		for i in 0 ..< len(args) {
			if !to_float(c, args, i) {
				return false
			}
		}
		return true
	}
	// Argument i matches args[0], or is a scalar of its base (backends
	// broadcast it).
	same_or_scalar :: proc(c: ^Checker, args: []Expr_Id, i: int) -> bool {
		t0 := expr_type(c.u, args[0])
		ti := expr_type(c.u, args[i])
		if ti == t0 || (is_scalar(ti) && ti.base == t0.base) {
			return true
		}
		if can_convert(ti, t0) {
			args[i] = make_convert(c, args[i], t0)
			return true
		}
		if is_scalar(ti) && can_convert(ti, scalar_of(t0)) {
			args[i] = make_convert(c, args[i], scalar_of(t0))
			return true
		}
		return false
	}
	gen_float :: proc(t: Type) -> bool {
		return is_sv(t) && t.base == .Float
	}
	// The first two arguments with their bases unified.
	unified :: proc(c: ^Checker, args: []Expr_Id) -> bool {
		if at(c, args, 0) != at(c, args, 1) {
			a0, a1 := args[0], args[1]
			if !unify_bases(c, &a0, &a1) {
				return false
			}
			args[0], args[1] = a0, a1
		}
		return true
	}
	n := len(args)
	switch info.args {
	case .None:
		return false
	case .Float:
		return to_float(c, args, 0) && is_sv(at(c, args, 0))
	case .Float_Exact:
		return gen_float(at(c, args, 0))
	case .Float_Or_Int:
		t := at(c, args, 0)
		return is_sv(t) && (t.base == .Float || t.base == .Int)
	case .Exact_Base:
		return is_sv(at(c, args, 0)) && at(c, args, 0).base == info.base
	case .Float_Same:
		if !floats(c, args) || !gen_float(at(c, args, 0)) {
			return false
		}
		for i in 1 ..< n {
			if !(same_or_scalar(c, args, i) if i in info.broadcast else at(c, args, i) == at(c, args, 0)) {
				return false
			}
		}
		return true
	case .Numeric_Same:
		if !is_sv(at(c, args, 0)) || at(c, args, 0).base == .Bool {
			return false
		}
		if at(c, args, 0).base != .Float {
			for i in 1 ..< n {
				if at(c, args, i).base == .Float {
					to_float(c, args, 0)
					break
				}
			}
		}
		for i in 1 ..< n {
			if !same_or_scalar(c, args, i) {
				return false
			}
		}
		return true
	case .Edges:
		if !floats(c, args) || !gen_float(at(c, args, n - 1)) {
			return false
		}
		t := at(c, args, n - 1)
		for i in 0 ..< n - 1 {
			if at(c, args, i) != t && !is_scalar(at(c, args, i)) {
				return false
			}
		}
		return at(c, args, 0) == at(c, args, n - 2)
	case .Mix_Bool:
		if !unified(c, args) {
			return false
		}
		return is_sv(at(c, args, 0)) && at(c, args, 0) == at(c, args, 1) && at(c, args, 2).rows == at(c, args, 0).rows
	case .Vec3:
		v3 := vec_type(.Float, 3)
		return floats(c, args) && at(c, args, 0) == v3 && at(c, args, 1) == v3
	case .Refract:
		return floats(c, args) && gen_float(at(c, args, 0)) && at(c, args, 1) == at(c, args, 0) && at(c, args, 2) == T_FLOAT
	case .Float_Vectors:
		return floats(c, args) && is_vector(at(c, args, 0)) && is_vector(at(c, args, 1))
	case .Matrix:
		return is_matrix(at(c, args, 0))
	case .Matrix_Same:
		return is_matrix(at(c, args, 0)) && at(c, args, 0) == at(c, args, 1)
	case .Square_Matrix:
		return is_matrix(at(c, args, 0)) && at(c, args, 0).cols == at(c, args, 0).rows
	case .Vector_Ordered, .Vector_Equal:
		if !is_vector(at(c, args, 0)) {
			return false
		}
		if info.args == .Vector_Ordered && !is_numeric_base(at(c, args, 0).base) {
			return false
		}
		return unified(c, args) && at(c, args, 0) == at(c, args, 1)
	case .Bool_Vector:
		return is_vector(at(c, args, 0)) && at(c, args, 0).base == .Bool
	case .Texture_Lod:
		return at(c, args, 0).base == .Sampler && at(c, args, 1) == texture_coord(at(c, args, 0)) && to_float(c, args, 2) && at(c, args, 2) == T_FLOAT
	case .Texture_Size:
		return at(c, args, 0).base == .Sampler && (at(c, args, 1) == T_INT || at(c, args, 1) == T_UINT)
	case .Texture_Grad:
		v2 := vec_type(.Float, 2)
		return at(c, args, 0).base == .Sampler && at(c, args, 1) == texture_coord(at(c, args, 0)) && at(c, args, 2) == v2 && at(c, args, 3) == v2
	}
	return false
}

// Options.num_work_groups_uniform's uniform: a name no shader can declare
// (as stage_entry's $uv and $color), so it never meets a user uniform in
// lookups or in the backends' member names (MSL: oksl_num_work_groups,
// outside the ok_ prefix of every user field).
@(private)
NUM_GROUPS_SYM :: "$num_work_groups"
