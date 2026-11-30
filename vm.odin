package oksl

import "base:runtime"

// CPU backend, part 1: lowering. Functions are inlined (recursion is
// rejected) into one flat instruction array over SoA registers: a slot is
// one scalar component across a batch of pixels, and dead slots are reused
// across non-overlapping live ranges. Divergent control flow runs every path
// with execution masks; only stores to variables honour the mask, so
// temporaries are computed for all lanes (helper lanes keep derivatives
// right). On supported hosts, `jit_compile` lowers the program directly into
// native SIMD machine code (`vm_jit.odin`).

LANES :: 64
// A set of lanes (execution, discard, break, ... masks).
Lane_Bits :: u16 when LANES <= 16 else (u32 when LANES <= 32 else u64)
Lane_Mask :: bit_set[0 ..< LANES;Lane_Bits]
ALL_LANES :: ~Lane_Mask{}

// Mask registers 0 and 1: the execution mask and the discarded lanes.
MASK_EXEC :: 0
MASK_DISCARD :: 1

VM_Op :: enum u8 {
	Nop,
	// Unmasked moves into temporaries.
	Mov,
	Splat,
	// dst + i = slot a, b, c or d for i < n (n <= 4): swizzles and
	// constructors from scattered components.
	Gather,
	// Masked stores into variables: dst = a for the lanes in exec.
	Store,
	Store_Zero,
	// Per-lane offsets in slot b (components): dst = a[off], a[off] = src.
	Load_Dyn,
	Store_Dyn,
	// k marks an operand that is a scalar, read for every component (1: a,
	// 2: b), instead of broadcast into a temporary.
	F_Add,
	F_Sub,
	F_Mul,
	F_Div,
	F_Neg,
	I_Add,
	I_Sub,
	I_Mul,
	I_Div,
	U_Div,
	I_Rem,
	U_Rem,
	I_Neg,
	F_Lt,
	F_Le,
	F_Gt,
	F_Ge,
	F_Eq,
	F_Ne,
	I_Lt,
	I_Le,
	I_Gt,
	I_Ge,
	U_Lt,
	U_Le,
	U_Gt,
	U_Ge,
	// Integer and bool (in)equality.
	I_Eq,
	I_Ne,
	B_And,
	B_Or,
	B_Not,
	Bit_And,
	Bit_Or,
	Bit_Xor,
	Bit_Not,
	Shl,
	Shr_I,
	Shr_U,
	F_To_I,
	F_To_U,
	I_To_F,
	U_To_F,
	B_To_F,
	F_To_B,
	I_To_B,
	// dst = c-lane ? a : b, per component (k = 1: cond c is scalar).
	Select,
	// Scalar bool: all / any of n components.
	All,
	Any,
	// k = Builtin: one, two or three float operands per component.
	F_Fn1,
	F_Fn2,
	F_Fn3,
	// k = Builtin: integer abs/sign/min/max/clamp (signed); U_* unsigned.
	I_Fn1,
	I_Fn2,
	I_Fn3,
	U_Fn2,
	U_Fn3,
	Dot,
	Length,
	Distance,
	Normalize,
	Cross,
	Faceforward,
	Reflect,
	Refract,
	// dst (n x d) = a (n rows x k cols) * b (k rows x d cols), column-major.
	Mat_Mul,
	// dst (k) = a (row vector of n) * b (n rows x k cols).
	Vec_Mat,
	// a is n rows x k cols.
	Transpose,
	Determinant,
	Inverse,
	// dst (n rows x k cols) = a (n) * b (k)^T.
	Outer,
	Deriv_X,
	Deriv_Y,
	Fwidth,
	// dst vec4 = channel k sampled at uv a, explicit lod b (n = 3: a + 2
	// is the layer).
	Texture,
	// The same at the lod a's quad derivatives pick, plus bias b.
	Texture_Bias,
	// dst ivec2 = channel k's size at lod a (n = 3: ivec3, z the layers).
	Texture_Size,
	// dst + i = buffer k's word a * b + c + i for i < n (a: the element
	// index in each lane, b: the element's words, c: the word in it, d: 1
	// when the buffer is writable); 0 past the buffer.
	Load_Buf,
	// Masks: dst = a.
	Mask_Copy,
	// dst = the lanes of a where cond slot b holds (k = 1: where it does not).
	Mask_Cond,
	// dst = a without the lanes of b, c, d and the discarded ones; unused
	// kill masks are -1.
	Mask_Restore,
	// dst = a + b (union).
	Mask_Or,
	Mask_Clear,
	// dst += exec, exec = {} (break, continue, return, discard).
	Mask_Kill,
	Jump,
	// Jump to a when exec is empty.
	Jump_If_None,
	// buffer k's word a * c + d + i = b + i for i < n, in exec.
	Store_Buf,
	// dst (4 slots) = image k at ivec2 a; image k at ivec2 a = b (4 slots)
	// in exec; dst ivec2 = image k's size.
	Image_Load,
	Image_Store,
	Image_Size,
	// dst vec4 = channel k's texel at ivec2 a (n 3: ivec3, its layer at
	// a + 2), lod b, 0 out of range (d: flip_y, p.y counted from the
	// level's bottom row).
	Texel_Fetch,
	// Shared memory: dst + i = shared[c + (k != 0 ? a : 0) + i];
	// shared[c + (k != 0 ? b : 0) + i] = a + i in exec.
	Load_Shared,
	Store_Shared,
	// dst = atomic op k (Atomic_Op) at word a with b (and c for Comp_Swap)
	// in exec (Atomic_Buf: buffer d; 0 past the buffer).
	Atomic_Shared,
	Atomic_Buf,
	Barrier,
}

@(private)
Atomic_Op :: enum u8 {
	Add,
	U_Min,
	S_Min,
	U_Max,
	S_Max,
	And,
	Or,
	Xor,
	Exchange,
	Comp_Swap,
}

// The ops that take a Builtin in k.
FN_OPS :: bit_set[VM_Op;u128]{.F_Fn1, .F_Fn2, .F_Fn3, .I_Fn1, .I_Fn2, .I_Fn3, .U_Fn2, .U_Fn3}

Instr :: struct {
	op:            VM_Op,
	n:             u8,
	k:             u8,
	dst, a, b, c:  i32,
	d:             i32,
}

// Copies a uniform from the block into packed slots before a run.
Uniform_Fill :: struct {
	slot:   i32,
	offset: i32,
	base:   Base,
}

Oplat_Handle_Bind :: struct {
	ptr_offset: i32,
	offset:     i32,
}

Oplat_Channel_Bind :: struct {
	tex: Oplat_Handle_Bind,
	smp: Oplat_Handle_Bind,
}

Oplat_Image_Bind :: struct {
	offset: i32,
	format: Image_Format,
}

Program :: struct {
	code:       []Instr,
	// code[:init_len] computes what is the same in every lane and batch
	// (from constants and uniforms alone): runner_begin runs it once.
	init_len:   int,
	num_slots:  int,
	num_masks:  int,
	// (slot, bits) constants written once per run.
	consts:     [][2]u32,
	fills:      []Uniform_Fill,
	// The stage inputs the runner fills per pixel (Stage_In, Frag_Coord)
	// and the outputs it reads back (Stage_Out).
	inputs:     []Program_Var,
	outputs:    []Program_Var,
	// Floats per vertex in the varyings' record.
	varying_floats: int,
	stage:          Stage,
	layout:         Layout,
	channel_arrays: bit_set[0 ..< SAMPLER_COUNT],
	oplat_channels: []Oplat_Channel_Bind,
	oplat_images:   []Oplat_Image_Bind,
	local_size:     [3]u32,
	num_buffers:    int,
	ptr_offsets:    []int,
	shared_words:   int,
	has_barrier:    bool,
	image_formats:  []Image_Format,
	// Packed slot ranges indexed by Load_Dyn or Store_Dyn (`pack_slots`).
	dyn_slots:      []Slots,
	// Optional native machine code compiled from `code` (`vm_jit.odin`).
	jit_mem:  []byte,
	jit_init: rawptr,
	jit_body: rawptr,
	jit_meta: rawptr,
}

// A stage variable's registers.
Program_Var :: struct {
	kind:     Interface_Kind,
	location: i32,
	slot:     i32,
	n:        i32,
	base:     Base,
	// Varyings: the float offset in the record (Interface_Var.offset).
	offset:   i32,
}

@(private)
Val :: struct {
	slot: i32,
	t:    Type,
}

// A place in registers: `base` (+ per-lane component offsets in `dyn`),
// optionally swizzled.
@(private)
LV :: struct {
	base:      i32,
	dyn:       i32,
	t:         Type,
	swz:       [4]u8,
	swz_len:   int,
	is_shared: bool,
}

@(private)
Lower :: struct {
	u:          ^Unit,
	checked:    ^Checked,
	code:       [dynamic]Instr,
	blocks:     [dynamic]Slots,
	next_slot:  i32,
	next_mask:  i32,
	sym_slot:   []i32,
	sym_shared: []i32,
	has_barrier: bool,
	// Channel / image index each sampler / image symbol refers to; push handle symbol for handles/params.
	sym_chan:   []i32,
	sym_img:    []i32,
	sym_handle: []Oplat_Handle_Ref,
	consts:    map[u32]i32,
	const_list: [dynamic][2]u32,
	fills:     [dynamic]Uniform_Fill,
	// Kill masks of the innermost loop and inlined function (-1: none).
	brk, cont: i32,
	ret:       i32,
	// Where a framed function's returns store (-1: unframed, or void).
	ret_slot:  i32,
	// An unframed function's value, from its only return (-1: none yet),
	// and the first slot made during its call.
	ret_val:   i32,
	ret_mark:  i32,
	// The symbols the program writes (assigned, incremented or passed out).
	written:   []bool,
	// Declarations directly in a switch body, given their slot and first
	// value by lower_switch before its labels.
	switch_decl: []bool,
	// The slots of the outputs and globals, [lo, hi): what an inlined
	// function can write besides its own variables.
	globals:   [2]i32,
}

@(private)
push_ptr_slot :: proc(u: ^Unit, c: ^Checked, sym: Sym_Id) -> int {
	slot := 0
	for sid in c.push.fields {
		if sid == sym {
			return slot
		}
		if u.syms[sid].storage == .Push_Ptr {
			slot += 1
		}
	}
	return 0
}

build_program :: proc(u: ^Unit, c: ^Checked) -> Program {
	heap := runtime.default_allocator()
	l := Lower {
		u          = u,
		checked    = c,
		code       = make([dynamic]Instr),
		blocks     = make([dynamic]Slots, 0, len(u.exprs) + 32, heap),
		next_mask  = 2,
		sym_slot    = make([]i32, len(u.syms)),
		sym_chan    = make([]i32, len(u.syms)),
		sym_img     = make([]i32, len(u.syms)),
		sym_handle  = make([]Oplat_Handle_Ref, len(u.syms)),
		switch_decl = make([]bool, len(u.syms)),
		consts    = make(map[u32]i32),
		const_list = make([dynamic][2]u32),
		fills     = make([dynamic]Uniform_Fill),
		brk       = -1,
		cont      = -1,
		ret       = -1,
		ret_slot  = -1,
		ret_val   = -1,
	}
	defer delete(l.blocks)
	for &ch in l.sym_chan {
		ch = -1
	}
	for &im in l.sym_img {
		im = -1
	}
	l.written = written_syms(u)
	p: Program
	p.stage = u.stage
	p.layout = u.layout
	p.local_size = c.local_size
	if u.layout == .Oplat && c.push.present {
		offs := make([dynamic]int)
		imgs := make([dynamic]Oplat_Image_Bind)
		ifmts := make([dynamic]Image_Format)
		for sid in c.push.fields {
			st := u.syms[sid].storage
			#partial switch st {
			case .Push_Ptr:
				append(&offs, u.syms[sid].index)
			case .Push_Texture, .Push_Sampler:
				l.sym_handle[sid] = {sym = sid, offset = i32(u.syms[sid].index)}
			case .Push_Image:
				fmt_q := image_format_of(sym_type(u, sid))
				l.sym_img[sid] = i32(len(imgs))
				append(&imgs, Oplat_Image_Bind{offset = i32(u.syms[sid].index), format = fmt_q})
				append(&ifmts, fmt_q)
			}
		}
		p.ptr_offsets = offs[:]
		p.num_buffers = len(p.ptr_offsets)
		p.oplat_images = imgs[:]
		p.image_formats = ifmts[:]
	} else {
		p.num_buffers = len(c.buffers)
	}
	if u.layout == .Oplat && len(c.oplat_channels) > 0 {
		to_bind :: proc(u: ^Unit, r: Oplat_Handle_Ref) -> Oplat_Handle_Bind {
			if r.ptr_sym != 0 {
				return {ptr_offset = i32(u.syms[r.ptr_sym].index), offset = r.offset}
			}
			return {ptr_offset = -1, offset = r.offset}
		}
		chans := make([]Oplat_Channel_Bind, len(c.oplat_channels))
		for ch, i in c.oplat_channels {
			chans[i] = {tex = to_bind(u, ch.tex), smp = to_bind(u, ch.smp)}
			if ch.arrayed {
				p.channel_arrays += {i}
			}
		}
		p.oplat_channels = chans
	}
	if len(c.shared_vars) > 0 {
		l.sym_shared = make([]i32, len(u.syms))
		for sh in c.shared_vars {
			l.sym_shared[sh] = i32(p.shared_words)
			p.shared_words += cc(&l, sym_type(u, sh))
		}
	}
	if len(c.images) > 0 {
		p.image_formats = make([]Image_Format, len(c.images))
		for im, i in c.images {
			p.image_formats[i] = image_format_of(sym_type(u, im))
		}
	}
	inputs := make([dynamic]Program_Var)
	outputs := make([dynamic]Program_Var)
	stage_var :: proc(l: ^Lower, row: Interface_Var) -> Program_Var {
		t := sym_type(l.u, row.sym)
		v := Program_Var{row.kind, row.binding, alloc_slots(l, cc(l, t)), i32(cc(l, t)), t.base, row.offset}
		l.sym_slot[row.sym] = v.slot
		return v
	}
	// The inputs, the uniforms, then the outputs and globals in one range.
	for row in c.interface {
		#partial switch row.kind {
		case .Channel:
			l.sym_chan[row.sym] = row.binding
			if sym_type(u, row.sym) == T_SAMPLER_ARRAY {
				p.channel_arrays += {int(row.binding)}
			}
		case .Storage_Image:
			l.sym_img[row.sym] = i32(u.syms[row.sym].index)
		case .Stage_In, .Frag_Coord, .Front_Facing, .Vertex_ID, .Instance_ID,
		     .Global_Invocation_ID, .Local_Invocation_ID, .Work_Group_ID, .Num_Work_Groups, .Local_Invocation_Index:
			append(&inputs, stage_var(&l, row))
		}
	}
	if u.layout == .Oplat && c.push.fixed_rule {
		for ch, i in c.channels {
			if ch != 0 {
				l.sym_chan[ch] = i32(i)
			}
		}
	}
	// Options.num_work_groups_uniform: the CPU knows the group count, and
	// reads it from run_compute's groups as without the option.
	if c.num_groups_uniform != 0 {
		append(&inputs, stage_var(&l, Interface_Var{kind = .Num_Work_Groups, sym = c.num_groups_uniform}))
	}
	for sym, i in u.syms {
		if i > 0 && sym.storage == .Work_Group_Size {
			l.sym_slot[i] = const_vec(&l, {c.local_size[0], c.local_size[1], c.local_size[2]})
		}
	}
	p.inputs = inputs[:]
	p.varying_floats = c.varying_floats
	// Uniform slots, filled from the block before each run.
	for sym, i in u.syms {
		if i == 0 {
			continue
		}
		if sym.storage == .Push_Field {
			t := ty(u, sym.type)
			slot := alloc_slots(&l, component_count(u, t))
			l.sym_slot[i] = slot
			k := slot
			append_push_fills(&l, u, t, &k, sym.index)
			continue
		}
		// Uniforms left out of the block (unused, index -1) have no slots.
		if (sym.storage != .Uniform && sym.storage != .Builtin_Uniform) || sym.index < 0 || Sym_Id(i) == c.num_groups_uniform {
			continue
		}
		t := ty(u, sym.type)
		slot := alloc_slots(&l, component_count(u, t))
		l.sym_slot[i] = slot
		if c.push.fixed_rule {
			buffer_loads(&l, t, slot, const_slot(&l, 0), 0, sym.index / 4, 0, writable = false)
			continue
		}
		elem := elem_type(t)
		count := max(int(t.array), 1)
		stride := std140_array_stride(t) if t.array > 0 else 0
		k := slot
		for e in 0 ..< count {
			for col in 0 ..< max(int(elem.cols), 1) {
				for row in 0 ..< int(elem.rows) {
					off := i32(sym.index + e * stride + col * 16 + row * 4)
					append(&l.fills, Uniform_Fill{k, off, elem.base})
					k += 1
				}
			}
		}
	}

	// Outputs and globals start at zero; the entry runs the globals'
	// initializers.
	l.globals[0] = l.next_slot
	for row in c.interface {
		if row.kind == .Stage_Out || row.kind == .Position || row.kind == .Sample_Mask {
			append(&outputs, stage_var(&l, row))
		}
	}
	p.outputs = outputs[:]
	for v in p.outputs {
		emit(&l, .Store_Zero, n = int(v.n), dst = v.slot)
	}
	for g in c.globals {
		t := sym_type(u, g)
		l.sym_slot[g] = alloc_slots(&l, component_count(u, t))
		emit(&l, .Store_Zero, n = component_count(u, t), dst = l.sym_slot[g])
	}
	l.globals[1] = l.next_slot
	inline_call(&l, c.entry, nil, nil)
	// The host reads the float outputs canonical (`canonical`).
	for &v in p.outputs {
		if v.base == .Float {
			v.slot = canonical(&l, v.slot, int(v.n))
		}
	}

	p.code = l.code[:]
	p.has_barrier = l.has_barrier
	p.num_slots = int(l.next_slot)
	p.num_masks = int(l.next_mask)
	p.consts = l.const_list[:]
	p.fills = l.fills[:]
	dce_program(&p, l.blocks[:])
	prune_program_io(&p, l.blocks[:])
	hoist_uniform(&p, l.blocks[:])
	new_blocks := rebuild_blocks(&p, l.blocks[:])
	defer delete(new_blocks, runtime.default_allocator())
	pack_slots(&p, new_blocks)
	jit_compile(&p)
	return p
}

// Emits Uniform_Fill entries for a push-block value at `base_off` under Odin
// layout: scalars/vectors at 4-byte components, square matrices at Odin column
// stride (8 / 12 / 16), structs at field offsets, arrays at element size.
@(private)
append_push_fills :: proc(l: ^Lower, u: ^Unit, t: Type, slot: ^i32, base_off: int) {
	if t.array > 0 {
		e := elem_type(t)
		stride := odin_array_stride(u, t)
		for i in 0 ..< int(t.array) {
			append_push_fills(l, u, e, slot, base_off + i * stride)
		}
		return
	}
	if t.base == .Struct {
		for f, fi in struct_fields(u, t.strukt) {
			off := odin_field_offset(u, t.strukt, i32(fi))
			append_push_fills(l, u, ty(u, f.type), slot, base_off + off)
		}
		return
	}
	if is_matrix(t) {
		col_stride := odin_matrix_stride(t)
		for col in 0 ..< int(t.cols) {
			for row in 0 ..< int(t.rows) {
				off := i32(base_off + col * col_stride + row * 4)
				append(&l.fills, Uniform_Fill{slot^, off, t.base})
				slot^ += 1
			}
		}
		return
	}
	for row in 0 ..< int(t.rows) {
		off := i32(base_off + row * 4)
		append(&l.fills, Uniform_Fill{slot^, off, t.base})
		slot^ += 1
	}
}

// The symbols some expression writes: the targets of assignments and
// increments and the arguments of out and inout parameters (each the
// variable at the root of its swizzles, fields and indices).
@(private)
written_syms :: proc(u: ^Unit) -> []bool {
	written := make([]bool, len(u.syms))
	for e, id in u.exprs {
		#partial switch e.kind {
		case .Assign, .Pre_Inc, .Pre_Dec, .Post_Inc, .Post_Dec:
			written[target_sym(u, e.a)] = true
		case .Call:
			if e.call == .Builtin && is_atomic_builtin(e.builtin) {
				args := args_of(u, Expr_Id(id))
				if len(args) > 0 {
					written[target_sym(u, args[0])] = true
				}
				continue
			}
			if e.call != .User {
				continue
			}
			ps := fparams(u, e.func)
			for a, i in args_of(u, Expr_Id(id)) {
				if i < len(ps) && ps[i].qual != .In {
					written[target_sym(u, a)] = true
				}
			}
		}
	}
	return written
}

// ---- helpers ----------------------------------------------------------------------------

// n float slots from a in new temporaries, every NaN as 0x7fc00000: a NaN's
// sign and payload depend on the CPU (x86 makes 0xffc00000, arm64
// 0x7fc00000) and on the operand order the compiler picks, so wherever a
// float's bits leave the program (outputs, buffer and image stores) or turn
// into an integer (floatBitsToInt and floatBitsToUint) they are made one.
@(private)
canonical :: proc(l: ^Lower, a: i32, n: int) -> i32 {
	s := alloc_slots(l, n)
	emit(l, .F_Fn1, n = n, k = int(Builtin.Float_Bits_To_Uint), dst = s, a = a)
	return s
}

@(private)
emit :: proc(l: ^Lower, op: VM_Op, n := 1, k := 0, dst: i32 = 0, a: i32 = 0, b: i32 = 0, c: i32 = 0, d: i32 = 0) -> int {
	append(&l.code, Instr{op = op, n = u8(n), k = u8(k), dst = dst, a = a, b = b, c = c, d = d})
	return len(l.code) - 1
}

@(private)
here :: proc(l: ^Lower) -> i32 {
	return i32(len(l.code))
}

@(private)
alloc_slots :: proc(l: ^Lower, n: int) -> i32 {
	s := l.next_slot
	w := i32(max(n, 1))
	l.next_slot += w
	append(&l.blocks, Slots{s, w})
	return s
}

@(private)
alloc_mask :: proc(l: ^Lower) -> i32 {
	m := l.next_mask
	l.next_mask += 1
	return m
}

@(private)
const_slot :: proc(l: ^Lower, bits: u32) -> i32 {
	if s, ok := l.consts[bits]; ok {
		return s
	}
	s := alloc_slots(l, 1)
	l.consts[bits] = s
	append(&l.const_list, [2]u32{u32(s), bits})
	return s
}

// The bits slot `s` holds when it is a constant. Slots are allocated in
// increasing order, so const_list is in slot order: a binary search.
@(private)
slot_const :: proc(l: ^Lower, s: i32) -> (bits: u32, ok: bool) {
	lo, hi := 0, len(l.const_list)
	for lo < hi {
		mid := (lo + hi) / 2
		if l.const_list[mid][0] < u32(s) {
			lo = mid + 1
		} else {
			hi = mid
		}
	}
	if lo == len(l.const_list) || l.const_list[lo][0] != u32(s) {
		return 0, false
	}
	return l.const_list[lo][1], true
}

// Consecutive slots holding `bits`, written once per run like any constant
// (a broadcast or a constructor of constants costs nothing per batch).
@(private)
const_vec :: proc(l: ^Lower, bits: []u32) -> i32 {
	if len(bits) == 1 {
		return const_slot(l, bits[0])
	}
	s := alloc_slots(l, len(bits))
	for b, i in bits {
		append(&l.const_list, [2]u32{u32(s + i32(i)), b})
	}
	return s
}

// The constants these slots hold, when every one is a constant.
@(private)
consts_of :: proc(l: ^Lower, slots: []i32) -> (bits: []u32, ok: bool) {
	for s in slots {
		slot_const(l, s) or_return
	}
	bits = make([]u32, len(slots), context.temp_allocator)
	for s, i in slots {
		bits[i], _ = slot_const(l, s)
	}
	return bits, true
}

@(private)
const_val :: proc(l: ^Lower, base: Base, v: f64) -> Val {
	bits: u32
	switch base {
	case .Float:
		bits = transmute(u32)f32(v)
	case .Int:
		bits = u32(i32(v))
	case .Uint, .Bool:
		bits = u32(v)
	case .Void, .Sampler, .Image, .Struct, .Texture, .Sampler_Handle:
	}
	return {const_slot(l, bits), {base = base, rows = 1}}
}

@(private)
cc :: proc(l: ^Lower, t: Type) -> int {
	return component_count(l.u, t)
}

// A temporary holding `v` broadcast to `n` components.
@(private)
widen :: proc(l: ^Lower, v: Val, n: int) -> i32 {
	if cc(l, v.t) == n || n == 1 {
		return v.slot
	}
	if bits, ok := slot_const(l, v.slot); ok {
		splat := make([]u32, n, context.temp_allocator)
		for &b in splat {
			b = bits
		}
		return const_vec(l, splat)
	}
	s := alloc_slots(l, n)
	emit(l, .Splat, n = n, dst = s, a = v.slot)
	return s
}

// Zero as a new slot's first value. A slot's first write covers every lane
// (Mov, Splat), its later ones only the running lanes (Store): lanes that
// aren't running compute their own values, never see what the slot held
// before, and so pass the same to a sampler and to derivatives in the JIT
// and the interpreter.
@(private)
define_zero :: proc(l: ^Lower, dst: i32, n: int) {
	emit(l, .Splat, n = n, dst = dst, a = const_val(l, .Float, 0).slot)
}

// Masked store of a value's components.
@(private)
store_val :: proc(l: ^Lower, dst: i32, v: Val) {
	emit(l, .Store, n = cc(l, v.t), dst = dst, a = v.slot)
}

@(private)
kills :: proc(l: ^Lower) -> (i32, i32, i32) {
	return l.brk, l.cont, l.ret
}

// ---- lvalues ----------------------------------------------------------------------------

@(private)
lower_lvalue :: proc(l: ^Lower, id: Expr_Id) -> LV {
	u := l.u
	e := u.exprs[id]
	#partial switch e.kind {
	case .Ident:
		if u.syms[e.sym].storage == .Shared {
			return {base = l.sym_shared[e.sym], dyn = -1, t = sym_type(u, e.sym), is_shared = true}
		}
		return {base = l.sym_slot[e.sym], dyn = -1, t = sym_type(u, e.sym)}
	case .Index:
		lv := lower_lvalue(l, e.a)
		rt := expr_type(u, id)
		ix := u.exprs[e.b]
		if lv.swz_len > 0 {
			if ix.kind == .Int_Lit || ix.kind == .Uint_Lit {
				lv.base += i32(lv.swz[int(ix.value)])
			} else {
				idx := lower_expr(l, e.b)
				clamped := alloc_slots(l, 1)
				emit(l, .I_Fn3, n = 1, k = int(Builtin.Clamp), dst = clamped, a = idx.slot, b = const_val(l, .Int, 0).slot, c = const_val(l, .Int, f64(lv.swz_len - 1)).slot)
				mapped := const_slot(l, u32(lv.swz[0]))
				for k in 1 ..< lv.swz_len {
					cond := alloc_slots(l, 1)
					emit(l, .I_Eq, dst = cond, a = clamped, b = const_slot(l, u32(k)))
					sel := alloc_slots(l, 1)
					emit(l, .Select, k = 1, dst = sel, a = const_slot(l, u32(lv.swz[k])), b = mapped, c = cond)
					mapped = sel
				}
				if lv.dyn >= 0 {
					sum := alloc_slots(l, 1)
					emit(l, .I_Add, n = 1, dst = sum, a = lv.dyn, b = mapped)
					mapped = sum
				}
				lv.dyn = mapped
			}
			lv.swz_len = 0
			lv.t = rt
			return lv
		}
		bt := lv.t
		limit: int
		switch {
		case is_array(bt):
			limit = int(bt.array)
		case is_matrix(bt):
			limit = int(bt.cols)
		case:
			limit = int(bt.rows)
		}
		size := cc(l, rt)
		if ix.kind == .Int_Lit || ix.kind == .Uint_Lit {
			lv.base += i32(int(ix.value) * size)
		} else {
			idx := lower_expr(l, e.b)
			lo := const_val(l, .Int, 0)
			hi := const_val(l, .Int, f64(limit - 1))
			clamped := alloc_slots(l, 1)
			emit(l, .I_Fn3, n = 1, k = int(Builtin.Clamp), dst = clamped, a = idx.slot, b = lo.slot, c = hi.slot)
			off := clamped
			if size != 1 {
				off = alloc_slots(l, 1)
				emit(l, .I_Mul, n = 1, dst = off, a = clamped, b = const_val(l, .Int, f64(size)).slot)
			}
			if lv.dyn >= 0 {
				sum := alloc_slots(l, 1)
				emit(l, .I_Add, n = 1, dst = sum, a = lv.dyn, b = off)
				off = sum
			}
			lv.dyn = off
		}
		lv.t = rt
		return lv
	case .Field:
		lv := lower_lvalue(l, e.a)
		if e.swizzle_len > 0 {
			if lv.swz_len == 0 {
				lv.swz = e.swizzle
			} else {
				composed: [4]u8
				for k in 0 ..< int(e.swizzle_len) {
					composed[k] = lv.swz[e.swizzle[k]]
				}
				lv.swz = composed
			}
			lv.swz_len = int(e.swizzle_len)
			return lv
		}
		off := 0
		for f, i in struct_fields(u, lv.t.strukt) {
			if i32(i) == e.field {
				break
			}
			off += cc(l, ty(u, f.type))
		}
		lv.base += i32(off)
		lv.t = expr_type(u, id)
		return lv
	}
	return {dyn = -1}
}

@(private)
load_lv :: proc(l: ^Lower, lv: LV) -> Val {
	if lv.is_shared {
		if lv.swz_len > 0 {
			n := lv.swz_len
			rt := vec_type(lv.t.base, n) if n > 1 else scalar_of(lv.t)
			consecutive := true
			for i in 1 ..< n {
				consecutive &&= lv.swz[i] == lv.swz[0] + u8(i)
			}
			s := alloc_slots(l, n)
			if consecutive {
				emit(l, .Load_Shared, n = n, k = 1 if lv.dyn >= 0 else 0, dst = s, a = lv.dyn if lv.dyn >= 0 else 0, c = lv.base + i32(lv.swz[0]))
				return {s, rt}
			}
			for i in 0 ..< n {
				emit(l, .Load_Shared, n = 1, k = 1 if lv.dyn >= 0 else 0, dst = s + i32(i), a = lv.dyn if lv.dyn >= 0 else 0, c = lv.base + i32(lv.swz[i]))
			}
			return {s, rt}
		}
		n := cc(l, lv.t)
		s := alloc_slots(l, n)
		emit(l, .Load_Shared, n = n, k = 1 if lv.dyn >= 0 else 0, dst = s, a = lv.dyn if lv.dyn >= 0 else 0, c = lv.base)
		return {s, lv.t}
	}
	if lv.swz_len > 0 {
		n := lv.swz_len
		rt := vec_type(lv.t.base, n) if n > 1 else scalar_of(lv.t)
		// Ascending consecutive components (.xy, .rgb, .yz) are the
		// variable's own slots, read in place like a whole variable.
		consecutive := lv.dyn < 0
		for i in 1 ..< n {
			consecutive &&= lv.swz[i] == lv.swz[0] + u8(i)
		}
		if consecutive {
			return {lv.base + i32(lv.swz[0]), rt}
		}
		s := alloc_slots(l, n)
		if lv.dyn < 0 {
			srcs: [4]i32
			for i in 0 ..< n {
				srcs[i] = lv.base + i32(lv.swz[i])
			}
			gather(l, s, srcs[:n])
			return {s, rt}
		}
		for i in 0 ..< n {
			emit(l, .Load_Dyn, n = 1, dst = s + i32(i), a = lv.base + i32(lv.swz[i]), b = lv.dyn)
		}
		return {s, rt}
	}
	if lv.dyn < 0 {
		return {lv.base, lv.t}
	}
	n := cc(l, lv.t)
	s := alloc_slots(l, n)
	emit(l, .Load_Dyn, n = n, dst = s, a = lv.base, b = lv.dyn)
	return {s, lv.t}
}

@(private)
store_lv :: proc(l: ^Lower, lv: LV, v: Val) {
	if lv.is_shared {
		if lv.swz_len > 0 {
			src := widen(l, v, lv.swz_len)
			for i in 0 ..< lv.swz_len {
				emit(l, .Store_Shared, n = 1, k = 1 if lv.dyn >= 0 else 0, a = src + i32(i), b = lv.dyn if lv.dyn >= 0 else 0, c = lv.base + i32(lv.swz[i]))
			}
			return
		}
		n := cc(l, lv.t)
		src := widen(l, v, n)
		emit(l, .Store_Shared, n = n, k = 1 if lv.dyn >= 0 else 0, a = src, b = lv.dyn if lv.dyn >= 0 else 0, c = lv.base)
		return
	}
	if lv.swz_len > 0 {
		src := widen(l, v, lv.swz_len)
		// A source read in place from the same variable (v.yz = v.xy) is
		// copied first: storing component by component would overwrite it.
		if lv.dyn < 0 && src < lv.base + i32(cc(l, lv.t)) && src + i32(lv.swz_len) > lv.base {
			tmp := alloc_slots(l, lv.swz_len)
			emit(l, .Mov, n = lv.swz_len, dst = tmp, a = src)
			src = tmp
		}
		for i in 0 ..< lv.swz_len {
			dst := lv.base + i32(lv.swz[i])
			if lv.dyn >= 0 {
				emit(l, .Store_Dyn, n = 1, dst = dst, a = src + i32(i), b = lv.dyn)
			} else {
				emit(l, .Store, n = 1, dst = dst, a = src + i32(i))
			}
		}
		return
	}
	n := cc(l, lv.t)
	src := widen(l, v, n)
	if lv.dyn >= 0 {
		emit(l, .Store_Dyn, n = n, dst = lv.base, a = src, b = lv.dyn)
	} else {
		emit(l, .Store, n = n, dst = lv.base, a = src)
	}
}

// A buffer element of type `t` at `word` of element `idx` (stride words
// each) into dst: a Load_Buf per scalar or vector, at `buf_field_offset`.
// Returns the slot after it.
@(private)
buffer_loads :: proc(l: ^Lower, t: Type, dst, idx, stride: i32, word, buf: int, writable := false) -> i32 {
	if t.array > 0 {
		et := elem_type(t)
		step := buf_stride(l.u, et) / 4
		next := dst
		for i in 0 ..< int(t.array) {
			next = buffer_loads(l, et, next, idx, stride, word + i * step, buf, writable)
		}
		return next
	}
	if is_matrix(t) {
		ct := column_type(t)
		step := odin_matrix_stride(t) / 4
		next := dst
		for c in 0 ..< int(t.cols) {
			next = buffer_loads(l, ct, next, idx, stride, word + c * step, buf, writable)
		}
		return next
	}
	if is_handle(t) {
		emit(l, .Load_Buf, n = 1, k = buf, dst = dst, a = idx, b = stride, c = i32(word), d = 1 if writable else 0)
		return dst + 1
	}
	if t.base != .Struct {
		if t.base == .Bool {
			tmp := alloc_slots(l, int(t.rows))
			emit(l, .Load_Buf, n = int(t.rows), k = buf, dst = tmp, a = idx, b = stride, c = i32(word), d = 1 if writable else 0)
			emit(l, .I_To_B, n = int(t.rows), dst = dst, a = tmp)
			return dst + i32(t.rows)
		}
		emit(l, .Load_Buf, n = int(t.rows), k = buf, dst = dst, a = idx, b = stride, c = i32(word), d = 1 if writable else 0)
		return dst + i32(t.rows)
	}
	next := dst
	for f, i in struct_fields(l.u, t.strukt) {
		ft := ty(l.u, f.type)
		off := buf_field_offset(l.u, t.strukt, i32(i))
		next = buffer_loads(l, ft, next, idx, stride, word + off / 4, buf, writable)
	}
	return next
}

@(private)
buffer_stores :: proc(l: ^Lower, t: Type, src, idx, stride: i32, word, buf: int) -> i32 {
	if t.array > 0 {
		et := elem_type(t)
		step := buf_stride(l.u, et) / 4
		next := src
		for i in 0 ..< int(t.array) {
			next = buffer_stores(l, et, next, idx, stride, word + i * step, buf)
		}
		return next
	}
	if is_matrix(t) {
		ct := column_type(t)
		step := odin_matrix_stride(t) / 4
		next := src
		for c in 0 ..< int(t.cols) {
			next = buffer_stores(l, ct, next, idx, stride, word + c * step, buf)
		}
		return next
	}
	if t.base != .Struct {
		v := canonical(l, src, int(t.rows)) if t.base == .Float else src
		emit(l, .Store_Buf, n = int(t.rows), k = buf, a = idx, b = v, c = stride, d = i32(word))
		return src + i32(t.rows)
	}
	next := src
	for f, i in struct_fields(l.u, t.strukt) {
		ft := ty(l.u, f.type)
		off := buf_field_offset(l.u, t.strukt, i32(i))
		next = buffer_stores(l, ft, next, idx, stride, word + off / 4, buf)
	}
	return next
}

@(private)
VM_Buf_LV :: struct {
	path:     Buf_Path,
	buf_idx:  int,
	writable: bool,
	idx_slot: i32,
	stride:   i32,
	word_off: int,
}

@(private)
lower_buf_dyn :: proc(l: ^Lower, dyn: Buf_Dyn) -> i32 {
	comp := lower_expr(l, dyn.expr)
	clamped := alloc_slots(l, 1)
	emit(l, .I_Fn3, k = int(Builtin.Clamp), dst = clamped, a = comp.slot, b = const_val(l, .Int, 0).slot, c = const_val(l, .Int, f64(dyn.limit - 1)).slot)
	cu := clamped
	if dyn.swz_len > 0 {
		mapped := const_slot(l, u32(dyn.swz[0]))
		for k in 1 ..< dyn.limit {
			cond := alloc_slots(l, 1)
			emit(l, .I_Eq, dst = cond, a = cu, b = const_slot(l, u32(k)))
			sel := alloc_slots(l, 1)
			emit(l, .Select, k = 1, dst = sel, a = const_slot(l, u32(dyn.swz[k])), b = mapped, c = cond)
			mapped = sel
		}
		cu = mapped
	}
	return cu
}

@(private)
lower_buf_lvalue :: proc(l: ^Lower, p: Buf_Path, snapshot := true) -> VM_Buf_LV {
	u := l.u
	sym := u.syms[p.sym]
	buf_idx: int
	writable: bool
	if sym.storage == .Push_Ptr {
		buf_idx = push_ptr_slot(u, l.checked, p.sym)
		writable = !sym.readonly
	} else {
		buf_idx = sym.index
		writable = !u.buffer_decls[l.checked.buffer_decls[buf_idx]].readonly
	}
	mark := l.next_slot
	idx := lower_expr(l, p.elem_idx)
	if len(p.dyns) == 0 {
		if snapshot {
			idx = snapshot_val(l, idx, mark)
		}
		return {path = p, buf_idx = buf_idx, writable = writable, idx_slot = idx.slot, stride = i32(p.stride_words), word_off = p.word_off}
	}
	cv, is_c := slot_const(l, idx.slot)
	if is_c && len(p.dyns) == 1 {
		off64 := u64(cv) * u64(p.stride_words) + u64(p.word_off)
		if off64 <= u64(max(i32)) {
			cu := lower_buf_dyn(l, p.dyns[0])
			return {path = p, buf_idx = buf_idx, writable = writable, idx_slot = cu, stride = i32(p.dyns[0].stride), word_off = int(off64)}
		}
	}
	base: i32
	has_base: bool
	if is_c {
		if cv != 0 {
			base = const_slot(l, cv * u32(p.stride_words))
			has_base = true
		}
	} else if p.stride_words == 1 {
		base = snapshot_val(l, idx, mark).slot
		has_base = true
	} else {
		base = alloc_slots(l, 1)
		emit(l, .I_Mul, dst = base, a = idx.slot, b = const_slot(l, u32(p.stride_words)))
		has_base = true
	}
	for dyn in p.dyns {
		cu := lower_buf_dyn(l, dyn)
		if dyn.stride != 1 {
			scaled := alloc_slots(l, 1)
			emit(l, .I_Mul, dst = scaled, a = cu, b = const_slot(l, u32(dyn.stride)))
			cu = scaled
		}
		if !has_base {
			base = cu
			has_base = true
		} else {
			word := alloc_slots(l, 1)
			emit(l, .I_Add, dst = word, a = base, b = cu)
			base = word
		}
	}
	return {path = p, buf_idx = buf_idx, writable = writable, idx_slot = base, stride = 1, word_off = p.word_off}
}

@(private)
load_buf_lv :: proc(l: ^Lower, blv: VM_Buf_LV) -> Val {
	p := blv.path
	if p.swz_len == 0 {
		s := alloc_slots(l, cc(l, p.type))
		buffer_loads(l, p.type, s, blv.idx_slot, blv.stride, blv.word_off, blv.buf_idx, blv.writable)
		return {s, p.type}
	}
	consecutive := true
	for k in 1 ..< p.swz_len {
		if p.swz[k] != p.swz[0] + u8(k) {
			consecutive = false
			break
		}
	}
	s := alloc_slots(l, p.swz_len)
	if consecutive {
		buffer_loads(l, p.type, s, blv.idx_slot, blv.stride, blv.word_off + int(p.swz[0]), blv.buf_idx, blv.writable)
		return {s, p.type}
	}
	st := scalar_of(p.type)
	loaded := [4]i32{-1, -1, -1, -1}
	for k in 0 ..< p.swz_len {
		c := p.swz[k]
		if loaded[c] >= 0 {
			emit(l, .Mov, n = 1, dst = s + i32(k), a = loaded[c])
		} else {
			buffer_loads(l, st, s + i32(k), blv.idx_slot, blv.stride, blv.word_off + int(c), blv.buf_idx, blv.writable)
			loaded[c] = s + i32(k)
		}
	}
	return {s, p.type}
}

@(private)
store_buf_lv :: proc(l: ^Lower, blv: VM_Buf_LV, v: Val) {
	p := blv.path
	if p.swz_len == 0 {
		src := widen(l, v, cc(l, p.type))
		buffer_stores(l, p.type, src, blv.idx_slot, blv.stride, blv.word_off, blv.buf_idx)
		return
	}
	src := widen(l, v, p.swz_len)
	if p.type.base == .Float {
		src = canonical(l, src, p.swz_len)
	}
	for k in 0 ..< p.swz_len {
		emit(l, .Store_Buf, n = 1, k = blv.buf_idx, a = blv.idx_slot, b = src + i32(k), c = blv.stride, d = i32(blv.word_off + int(p.swz[k])))
	}
}

@(private)
addressable_vm :: proc(l: ^Lower, id: Expr_Id) -> bool {
	e := l.u.exprs[id]
	#partial switch e.kind {
	case .Ident:
		st := l.u.syms[e.sym].storage
		return st != .Channel && st != .Storage_Image && st != .Push_Texture && st != .Push_Sampler && st != .Push_Image
	case .Index:
		return addressable_vm(l, e.a)
	case .Field:
		return addressable_vm(l, e.a)
	}
	return false
}

// ---- statements -------------------------------------------------------------------------

@(private)
lower_stmt :: proc(l: ^Lower, id: Stmt_Id) {
	u := l.u
	if id == 0 {
		return
	}
	st := u.stmts[id]
	switch st.kind {
	case .Empty:
	case .Block:
		stmts := list(u, st.body)
		skips: [32]int
		n_skips := 0
		for b, i in stmts {
			lower_stmt(l, Stmt_Id(b))
			if i + 1 < len(stmts) && n_skips < len(skips) && kills_lanes(u, Stmt_Id(b), false, false) {
				skips[n_skips] = emit(l, .Jump_If_None)
				n_skips += 1
			}
		}
		end := here(l)
		for j in skips[:n_skips] {
			l.code[j].a = end
		}
	case .Decl:
		for d in list(u, st.decls) {
			v := u.vars[d]
			t := sym_type(u, v.sym)
			n := cc(l, t)
			if l.switch_decl[v.sym] {
				// Defined by lower_switch: the lanes this case runs store.
				if v.init != 0 {
					val := lower_expr(l, v.init)
					emit(l, .Store, n = n, dst = l.sym_slot[v.sym], a = val.slot)
				}
				continue
			}
			if v.init == 0 {
				l.sym_slot[v.sym] = alloc_slots(l, n)
				define_zero(l, l.sym_slot[v.sym], n)
				continue
			}
			// The checker resolves the initializer before declaring the
			// variable, so it never reads the variable's slot.
			mark := l.next_slot
			val := lower_expr(l, v.init)
			// A value made for this initializer alone is the variable,
			// unless the variable is written: variables are written only by
			// stores, so an instruction's registers are its own.
			if !l.written[v.sym] && owned(l, val, mark) {
				l.sym_slot[v.sym] = val.slot
				continue
			}
			l.sym_slot[v.sym] = alloc_slots(l, n)
			emit(l, .Mov, n = n, dst = l.sym_slot[v.sym], a = val.slot)
		}
	case .Expr:
		lower_expr(l, st.expr)
	case .If:
		c := lower_expr(l, st.expr)
		save := alloc_mask(l)
		emit(l, .Mask_Copy, dst = save, a = MASK_EXEC)
		if st.else_ == 0 {
			emit(l, .Mask_Cond, dst = MASK_EXEC, a = save, b = c.slot)
			skip_then := emit(l, .Jump_If_None)
			lower_stmt(l, st.then_)
			l.code[skip_then].a = here(l)
		} else {
			then_m := alloc_mask(l)
			emit(l, .Mask_Cond, dst = then_m, a = save, b = c.slot)
			emit(l, .Mask_Copy, dst = MASK_EXEC, a = then_m)
			skip_then := emit(l, .Jump_If_None)
			lower_stmt(l, st.then_)
			l.code[skip_then].a = here(l)
			emit(l, .Mask_Restore, dst = MASK_EXEC, a = save, b = then_m, c = -1, d = -1)
			skip_else := emit(l, .Jump_If_None)
			lower_stmt(l, st.else_)
			l.code[skip_else].a = here(l)
		}
		b, cn, r := kills(l)
		emit(l, .Mask_Restore, dst = MASK_EXEC, a = save, b = b, c = cn, d = r)
	case .For, .While, .Do_While:
		lower_loop(l, st)
	case .Switch:
		lower_switch(l, st)
	case .Case, .Default:
		// Handled by lower_switch.
	case .Break:
		emit(l, .Mask_Kill, dst = l.brk)
	case .Continue:
		emit(l, .Mask_Kill, dst = l.cont)
	case .Discard:
		emit(l, .Mask_Kill, dst = MASK_DISCARD)
	case .Return:
		if st.expr != 0 {
			v := lower_expr(l, st.expr)
			if l.ret_slot >= 0 {
				store_val(l, l.ret_slot, v)
			} else if owned(l, v, l.ret_mark) {
				// An unframed function's only return, at its end: a value
				// made during the call is the call's value.
				l.ret_val = v.slot
			} else {
				l.ret_val = alloc_slots(l, cc(l, v.t))
				emit(l, .Mov, n = cc(l, v.t), dst = l.ret_val, a = v.slot)
			}
		}
		// Without a return mask the return is the function's last
		// statement: nothing follows it.
		if l.ret >= 0 {
			emit(l, .Mask_Kill, dst = l.ret)
		}
	}
}

// Whether a `return` can leave a function before its end (anywhere but as
// its last top-level statement). Calls to one that can't need no return
// mask.
@(private)
returns_early :: proc(u: ^Unit, body: Stmt_Id) -> bool {
	stmts := list(u, u.stmts[body].body)
	for s, i in stmts {
		if i == len(stmts) - 1 && u.stmts[s].kind == .Return {
			break
		}
		if has_return(u, Stmt_Id(s)) {
			return true
		}
	}
	return false
}

@(private)
has_return :: proc(u: ^Unit, id: Stmt_Id) -> bool {
	if id == 0 {
		return false
	}
	st := u.stmts[id]
	#partial switch st.kind {
	case .Return:
		return true
	case .Block, .Switch:
		for s in list(u, st.body) {
			if has_return(u, Stmt_Id(s)) {
				return true
			}
		}
	case .If:
		return has_return(u, st.then_) || has_return(u, st.else_)
	case .For, .While, .Do_While:
		return has_return(u, st.then_)
	}
	return false
}

@(private)
always_returns :: proc(u: ^Unit, id: Stmt_Id) -> bool {
	if id == 0 {
		return false
	}
	st := u.stmts[id]
	#partial switch st.kind {
	case .Return:
		return true
	case .Block:
		for s in list(u, st.body) {
			if always_returns(u, Stmt_Id(s)) {
				return true
			}
		}
	case .If:
		return st.else_ != 0 && always_returns(u, st.then_) && always_returns(u, st.else_)
	}
	return false
}

// Whether `id` can remove lanes from the enclosing block's MASK_EXEC
// (return, discard, or a break/continue not caught inside `id`).
@(private)
kills_lanes :: proc(u: ^Unit, id: Stmt_Id, in_loop, in_switch: bool) -> bool {
	if id == 0 {
		return false
	}
	st := u.stmts[id]
	#partial switch st.kind {
	case .Return, .Discard:
		return true
	case .Break:
		return !in_loop && !in_switch
	case .Continue:
		return !in_loop
	case .Block:
		for s in list(u, st.body) {
			if kills_lanes(u, Stmt_Id(s), in_loop, in_switch) {
				return true
			}
		}
	case .If:
		return kills_lanes(u, st.then_, in_loop, in_switch) || kills_lanes(u, st.else_, in_loop, in_switch)
	case .Switch:
		for s in list(u, st.body) {
			if kills_lanes(u, Stmt_Id(s), in_loop, true) {
				return true
			}
		}
	case .For, .While, .Do_While:
		return kills_lanes(u, st.then_, true, in_switch)
	}
	return false
}

@(private)
lower_loop :: proc(l: ^Lower, st: Stmt) {
	lower_stmt(l, st.init)
	entry := alloc_mask(l)
	live := alloc_mask(l)
	brk := alloc_mask(l)
	cont := alloc_mask(l)
	emit(l, .Mask_Copy, dst = entry, a = MASK_EXEC)
	emit(l, .Mask_Copy, dst = live, a = MASK_EXEC)
	emit(l, .Mask_Clear, dst = brk)
	outer_brk, outer_cont := l.brk, l.cont
	l.brk, l.cont = brk, cont

	top := here(l)
	emit(l, .Mask_Clear, dst = cont)
	emit(l, .Mask_Copy, dst = MASK_EXEC, a = live)
	if st.kind != .Do_While && st.expr != 0 {
		c := lower_expr(l, st.expr)
		emit(l, .Mask_Cond, dst = live, a = live, b = c.slot)
		emit(l, .Mask_Copy, dst = MASK_EXEC, a = live)
	}
	exit := emit(l, .Jump_If_None)
	lower_stmt(l, st.then_)
	// Continue point: lanes that broke or returned stop iterating.
	emit(l, .Mask_Restore, dst = live, a = live, b = brk, c = l.ret, d = -1)
	emit(l, .Mask_Copy, dst = MASK_EXEC, a = live)
	if st.kind == .Do_While {
		c := lower_expr(l, st.expr)
		emit(l, .Mask_Cond, dst = live, a = live, b = c.slot)
	} else if st.step != 0 {
		lower_expr(l, st.step)
	}
	emit(l, .Jump, a = top)
	l.code[exit].a = here(l)

	l.brk, l.cont = outer_brk, outer_cont
	b, cn, r := kills(l)
	emit(l, .Mask_Restore, dst = MASK_EXEC, a = entry, b = b, c = cn, d = r)
}

// A switch under masks: nothing runs before the first label; at each label
// the lanes whose selector matches it join the running ones (the default
// takes the lanes no case matches), so earlier lanes fall through. break
// kills lanes into the switch's own mask, and they resume after it.
@(private)
lower_switch :: proc(l: ^Lower, st: Stmt) {
	u := l.u
	sel := lower_expr(l, st.expr)
	body := list(u, st.body)
	// One bool slot per label; `any` holds whether some case matched.
	conds := make([]i32, len(body), context.temp_allocator)
	any := const_val(l, .Bool, 0).slot
	for b, i in body {
		if u.stmts[b].kind != .Case {
			continue
		}
		conds[i] = alloc_slots(l, 1)
		emit(l, .I_Eq, dst = conds[i], a = sel.slot, b = const_slot(l, u32(u.stmts[b].value)))
		next := alloc_slots(l, 1)
		emit(l, .B_Or, dst = next, a = any, b = conds[i])
		any = next
	}
	entry := alloc_mask(l)
	joining := alloc_mask(l)
	brk := alloc_mask(l)
	// A label can jump over an earlier case's declaration, so the body's own
	// declarations get their slots and first values here, in every lane:
	// lanes that skip one see 0, whichever cases a batch runs.
	for b in body {
		if u.stmts[b].kind != .Decl {
			continue
		}
		for d in list(u, u.stmts[b].decls) {
			sym := u.vars[d].sym
			n := cc(l, sym_type(u, sym))
			l.sym_slot[sym] = alloc_slots(l, n)
			define_zero(l, l.sym_slot[sym], n)
			l.switch_decl[sym] = true
		}
	}
	emit(l, .Mask_Copy, dst = entry, a = MASK_EXEC)
	emit(l, .Mask_Clear, dst = brk)
	emit(l, .Mask_Clear, dst = MASK_EXEC)
	outer_brk := l.brk
	l.brk = brk
	// Lanes join only at labels, so the statements after a run of labels
	// are skipped when none runs them.
	skip := -1
	for b, i in body {
		kind := u.stmts[b].kind
		if kind == .Case || kind == .Default {
			if skip >= 0 {
				l.code[skip].a = here(l)
				skip = -1
			}
		} else if skip < 0 {
			skip = emit(l, .Jump_If_None)
		}
		#partial switch kind {
		case .Case:
			emit(l, .Mask_Cond, dst = joining, a = entry, b = conds[i])
			emit(l, .Mask_Or, dst = MASK_EXEC, a = MASK_EXEC, b = joining)
		case .Default:
			emit(l, .Mask_Cond, k = 1, dst = joining, a = entry, b = any)
			emit(l, .Mask_Or, dst = MASK_EXEC, a = MASK_EXEC, b = joining)
		case:
			lower_stmt(l, Stmt_Id(b))
		}
	}
	if skip >= 0 {
		l.code[skip].a = here(l)
	}
	l.brk = outer_brk
	b, cn, r := kills(l)
	emit(l, .Mask_Restore, dst = MASK_EXEC, a = entry, b = b, c = cn, d = r)
}

// Inlines a call: `vals` for `in` arguments, `lvs` / `buf_lvs` for out/inout ones.
@(private)
inline_call :: proc(l: ^Lower, f: Func_Id, vals: []Val, lvs: []LV, res_args: []i32 = nil, buf_lvs: []VM_Buf_LV = nil, is_buf_lv: []bool = nil, handle_args: []Oplat_Handle_Ref = nil) -> Val {
	u := l.u
	mark := l.next_slot
	ps := fparams(u, f)
	for p, i in ps {
		if p.sym == 0 {
			continue
		}
		t := ty(u, p.type)
		if t.base == .Sampler {
			l.sym_chan[p.sym] = res_args[i] if res_args != nil else -1
			continue
		}
		if t.base == .Image {
			l.sym_img[p.sym] = res_args[i] if res_args != nil else -1
			continue
		}
		if is_handle(t) {
			l.sym_handle[p.sym] = handle_args[i] if handle_args != nil else ABSENT_HANDLE_REF
			continue
		}
		n := cc(l, t)
		if p.qual == .In {
			arg := widen(l, vals[i], n)
			// A parameter the function never writes reads its argument in
			// place, unless that is an output or a global, which the
			// function could write meanwhile.
			if !l.written[p.sym] && (arg < l.globals[0] || arg >= l.globals[1]) {
				l.sym_slot[p.sym] = arg
				continue
			}
			l.sym_slot[p.sym] = alloc_slots(l, n)
			emit(l, .Mov, n = n, dst = l.sym_slot[p.sym], a = arg)
			continue
		}
		slot := alloc_slots(l, n)
		l.sym_slot[p.sym] = slot
		#partial switch p.qual {
		case .Inout:
			src_slot: i32
			if vals[i].slot >= 0 {
				src_slot = vals[i].slot
			} else {
				src_slot = load_buf_lv(l, buf_lvs[i]).slot if is_buf_lv != nil && is_buf_lv[i] else load_lv(l, lvs[i]).slot
			}
			emit(l, .Mov, n = n, dst = slot, a = src_slot)
		case .Out:
			define_zero(l, slot, n)
		}
	}
	ret_t := ty(u, u.funcs[f].ret)
	result := Val{-1, ret_t}
	outer := [6]i32{l.brk, l.cont, l.ret, l.ret_slot, l.ret_val, l.ret_mark}
	body := u.func_decls[u.funcs[f].decl].body
	// A return mask only when a return can leave early.
	framed := returns_early(u, body)
	l.brk, l.cont = -1, -1
	l.ret = alloc_mask(l) if framed else -1
	l.ret_slot, l.ret_val, l.ret_mark = -1, -1, mark
	if ret_t != T_VOID && framed {
		result.slot = alloc_slots(l, cc(l, ret_t))
		define_zero(l, result.slot, cc(l, ret_t))
		l.ret_slot = result.slot
	}
	save: i32
	if framed {
		save = alloc_mask(l)
		emit(l, .Mask_Copy, dst = save, a = MASK_EXEC)
		emit(l, .Mask_Clear, dst = l.ret)
	}
	lower_stmt(l, body)
	if ret_t != T_VOID && !framed {
		// Its only return's value (none: zero).
		if l.ret_val >= 0 {
			result.slot = l.ret_val
		} else {
			result.slot = alloc_slots(l, cc(l, ret_t))
			define_zero(l, result.slot, cc(l, ret_t))
		}
	}
	l.brk, l.cont, l.ret, l.ret_slot, l.ret_val, l.ret_mark = outer[0], outer[1], outer[2], outer[3], outer[4], outer[5]
	if framed {
		b, cn, r := kills(l)
		emit(l, .Mask_Restore, dst = MASK_EXEC, a = save, b = b, c = cn, d = r)
	}
	for p, i in ps {
		t := ty(u, p.type)
		if p.qual != .In && t.base != .Sampler && t.base != .Image && p.sym != 0 {
			if is_buf_lv != nil && is_buf_lv[i] {
				store_buf_lv(l, buf_lvs[i], {l.sym_slot[p.sym], t})
			} else {
				store_lv(l, lvs[i], {l.sym_slot[p.sym], t})
			}
		}
	}
	return result
}

// ---- expressions ------------------------------------------------------------------------

@(private)
lower_expr :: proc(l: ^Lower, id: Expr_Id) -> Val {
	u := l.u
	e := u.exprs[id]
	t := ty(u, e.type)
	switch e.kind {
	case .None:
		return {}
	case .Int_Lit:
		return {const_slot(l, u32(e.value)), T_INT}
	case .Uint_Lit:
		return {const_slot(l, u32(e.value)), T_UINT}
	case .Float_Lit:
		return {const_slot(l, transmute(u32)f32(lit_f64(e))), T_FLOAT}
	case .Bool_Lit:
		return {const_slot(l, u32(e.value)), T_BOOL}
	case .Ident:
		if u.syms[e.sym].storage == .Shared {
			return load_lv(l, lower_lvalue(l, id))
		}
		return {l.sym_slot[e.sym], t}
	case .Convert:
		v := lower_expr(l, e.a)
		return convert_val(l, v, t)
	case .Buffer_Load:
		bp, _ := buf_path(u, id)
		return load_buf_lv(l, lower_buf_lvalue(l, bp, snapshot = false))
	case .Comma:
		lower_expr(l, e.a)
		return lower_expr(l, e.b)
	case .Length:
		at := expr_type(u, e.a)
		n := at.array if is_array(at) else (i32(at.cols) if is_matrix(at) else i32(at.rows))
		return const_val(l, .Int, f64(n))
	case .Unary:
		v := lower_expr(l, e.a)
		n := cc(l, t)
		s := alloc_slots(l, n)
		#partial switch e.op {
		case .Plus:
			return v
		case .Minus:
			emit(l, .F_Neg if t.base == .Float else .I_Neg, n = n, dst = s, a = v.slot)
		case .Bang:
			emit(l, .B_Not, n = n, dst = s, a = v.slot)
		case .Tilde:
			emit(l, .Bit_Not, n = n, dst = s, a = v.slot)
		}
		return {s, t}
	case .Binary:
		#partial switch e.op {
		case .And_And, .Or_Or:
			return lower_short_circuit(l, e)
		}
		mark := l.next_slot
		a := lower_expr(l, e.a)
		if may_write(u, e.b) {
			a = snapshot_val(l, a, mark)
		}
		b := lower_expr(l, e.b)
		return binop_vm(l, e.op, a, b, t)
	case .Assign:
		if bp, is_buf := buf_path(u, e.a); is_buf {
			blv := lower_buf_lvalue(l, bp)
			v := lower_expr(l, e.b)
			if e.op != .Eq {
				old := load_buf_lv(l, blv)
				v = binop_vm(l, compound_op(e.op), old, v, expr_type(u, e.a))
			}
			store_buf_lv(l, blv, v)
			return v
		}
		lv := lower_lvalue(l, e.a)
		v := lower_expr(l, e.b)
		if e.op != .Eq {
			old := load_lv(l, lv)
			v = binop_vm(l, compound_op(e.op), old, v, expr_type(u, e.a))
		}
		store_lv(l, lv, v)
		return v
	case .Pre_Inc, .Pre_Dec, .Post_Inc, .Post_Dec:
		if bp, is_buf := buf_path(u, e.a); is_buf {
			blv := lower_buf_lvalue(l, bp)
			cur := load_buf_lv(l, blv)
			inc := e.kind == .Pre_Inc || e.kind == .Post_Inc
			nv := binop_vm(l, .Plus if inc else .Minus, cur, const_val(l, t.base, 1), t)
			store_buf_lv(l, blv, nv)
			return nv if e.kind == .Pre_Inc || e.kind == .Pre_Dec else cur
		}
		lv := lower_lvalue(l, e.a)
		cur := load_lv(l, lv)
		inc := e.kind == .Pre_Inc || e.kind == .Post_Inc
		if e.kind == .Pre_Inc || e.kind == .Pre_Dec {
			nv := binop_vm(l, .Plus if inc else .Minus, cur, const_val(l, t.base, 1), t)
			store_lv(l, lv, nv)
			return nv
		}
		n := cc(l, t)
		old := alloc_slots(l, n)
		emit(l, .Mov, n = n, dst = old, a = cur.slot)
		nv := binop_vm(l, .Plus if inc else .Minus, cur, const_val(l, t.base, 1), t)
		store_lv(l, lv, nv)
		return {old, t}
	case .Ternary:
		c := lower_expr(l, e.a)
		n := cc(l, t)
		if n == 0 {
			save := alloc_mask(l)
			then_m := alloc_mask(l)
			emit(l, .Mask_Copy, dst = save, a = MASK_EXEC)
			emit(l, .Mask_Cond, dst = then_m, a = save, b = c.slot)
			emit(l, .Mask_Copy, dst = MASK_EXEC, a = then_m)
			skip_a := emit(l, .Jump_If_None)
			lower_expr(l, e.b)
			l.code[skip_a].a = here(l)
			emit(l, .Mask_Restore, dst = MASK_EXEC, a = save, b = then_m, c = -1, d = -1)
			skip_b := emit(l, .Jump_If_None)
			lower_expr(l, e.c)
			l.code[skip_b].a = here(l)
			b, cn, r := kills(l)
			emit(l, .Mask_Restore, dst = MASK_EXEC, a = save, b = b, c = cn, d = r)
			return {-1, T_VOID}
		}
		budget := 12
		if can_select_expr(u, e.b, &budget) && can_select_expr(u, e.c, &budget) {
			va := widen(l, lower_expr(l, e.b), n)
			vb := widen(l, lower_expr(l, e.c), n)
			res := alloc_slots(l, n)
			emit(l, .Select, n = n, k = 1, dst = res, a = va, b = vb, c = c.slot)
			return {res, t}
		}
		res := alloc_slots(l, n)
		define_zero(l, res, n)
		save := alloc_mask(l)
		then_m := alloc_mask(l)
		emit(l, .Mask_Copy, dst = save, a = MASK_EXEC)
		emit(l, .Mask_Cond, dst = then_m, a = save, b = c.slot)
		emit(l, .Mask_Copy, dst = MASK_EXEC, a = then_m)
		skip_a := emit(l, .Jump_If_None)
		va := lower_expr(l, e.b)
		emit(l, .Store, n = n, dst = res, a = widen(l, va, n))
		l.code[skip_a].a = here(l)
		emit(l, .Mask_Restore, dst = MASK_EXEC, a = save, b = then_m, c = -1, d = -1)
		skip_b := emit(l, .Jump_If_None)
		vb := lower_expr(l, e.c)
		emit(l, .Store, n = n, dst = res, a = widen(l, vb, n))
		l.code[skip_b].a = here(l)
		b, cn, r := kills(l)
		emit(l, .Mask_Restore, dst = MASK_EXEC, a = save, b = b, c = cn, d = r)
		return {res, t}
	case .Index:
		if addressable_vm(l, e.a) {
			return load_lv(l, lower_lvalue(l, id))
		}
		if bp, is_buf := buf_path(u, id); is_buf {
			return load_buf_lv(l, lower_buf_lvalue(l, bp, snapshot = false))
		}
		mark := l.next_slot
		base := lower_expr(l, e.a)
		if may_write(u, e.b) {
			base = snapshot_val(l, base, mark)
		}
		bt := base.t
		size := cc(l, t)
		ix := u.exprs[e.b]
		if ix.kind == .Int_Lit || ix.kind == .Uint_Lit {
			return {base.slot + i32(int(ix.value) * size), t}
		}
		lv := LV{base = base.slot, dyn = -1, t = bt}
		limit := int(bt.array) if is_array(bt) else (int(bt.cols) if is_matrix(bt) else int(bt.rows))
		idx := lower_expr(l, e.b)
		clamped := alloc_slots(l, 1)
		emit(l, .I_Fn3, n = 1, k = int(Builtin.Clamp), dst = clamped, a = idx.slot, b = const_val(l, .Int, 0).slot, c = const_val(l, .Int, f64(limit - 1)).slot)
		off := clamped
		if size != 1 {
			off = alloc_slots(l, 1)
			emit(l, .I_Mul, n = 1, dst = off, a = clamped, b = const_val(l, .Int, f64(size)).slot)
		}
		lv.dyn = off
		lv.t = t
		return load_lv(l, lv)
	case .Field:
		if addressable_vm(l, e.a) {
			return load_lv(l, lower_lvalue(l, id))
		}
		if bp, is_buf := buf_path(u, id); is_buf {
			return load_buf_lv(l, lower_buf_lvalue(l, bp, snapshot = false))
		}
		base := lower_expr(l, e.a)
		if e.swizzle_len > 0 {
			lv := LV{base = base.slot, dyn = -1, t = base.t, swz = e.swizzle, swz_len = int(e.swizzle_len)}
			if is_scalar(base.t) {
				// Swizzling a scalar repeats it.
				return {widen(l, base, int(e.swizzle_len)), t}
			}
			return load_lv(l, lv)
		}
		off := 0
		for f, i in struct_fields(u, base.t.strukt) {
			if i32(i) == e.field {
				break
			}
			off += cc(l, ty(u, f.type))
		}
		return {base.slot + i32(off), t}
	case .Call:
		switch e.call {
		case .User:
			return lower_user_call(l, id)
		case .Builtin:
			return lower_builtin(l, id)
		case .Constructor:
			return lower_constructor(l, id)
		case .None:
		}
	}
	return {}
}

@(private)
lower_short_circuit :: proc(l: ^Lower, e: Expr) -> Val {
	a := lower_expr(l, e.a)
	res := alloc_slots(l, 1)
	emit(l, .Mov, dst = res, a = a.slot)
	save := alloc_mask(l)
	emit(l, .Mask_Copy, dst = save, a = MASK_EXEC)
	// && evaluates b where a holds, || where it does not.
	emit(l, .Mask_Cond, k = 0 if e.op == .And_And else 1, dst = MASK_EXEC, a = save, b = a.slot)
	skip := emit(l, .Jump_If_None)
	b := lower_expr(l, e.b)
	emit(l, .Store, dst = res, a = b.slot)
	l.code[skip].a = here(l)
	bk, cn, r := kills(l)
	emit(l, .Mask_Restore, dst = MASK_EXEC, a = save, b = bk, c = cn, d = r)
	return {res, T_BOOL}
}

// Whether a ternary branch is side-effect-free and small enough to evaluate
// unconditionally for a branchless Select (no assignments, user calls,
// texture ops, buffer loads or dynamic indexing).
@(private)
can_select_expr :: proc(u: ^Unit, id: Expr_Id, budget: ^int) -> bool {
	if id == 0 || budget^ <= 0 {
		return false
	}
	budget^ -= 1
	e := u.exprs[id]
	#partial switch e.kind {
	case .Int_Lit, .Uint_Lit, .Float_Lit, .Bool_Lit, .Ident, .Length:
		return true
	case .Convert, .Unary, .Field:
		return can_select_expr(u, e.a, budget)
	case .Index:
		ix := u.exprs[e.b]
		return (ix.kind == .Int_Lit || ix.kind == .Uint_Lit) && can_select_expr(u, e.a, budget)
	case .Binary:
		return e.op != .And_And && e.op != .Or_Or && can_select_expr(u, e.a, budget) && can_select_expr(u, e.b, budget)
	case .Ternary:
		return can_select_expr(u, e.a, budget) && can_select_expr(u, e.b, budget) && can_select_expr(u, e.c, budget)
	case .Call:
		if e.call == .User {
			return false
		}
		if e.call == .Builtin && (e.builtin == .Texture || e.builtin == .Texture_Lod || e.builtin == .Texel_Fetch || e.builtin == .Texture_Grad || e.builtin == .Texture_Size || e.builtin == .Image_Load || e.builtin == .Image_Store || e.builtin == .Image_Size || is_barrier_builtin(e.builtin) || is_atomic_builtin(e.builtin)) {
			return false
		}
		for a in args_of(u, id) {
			if !can_select_expr(u, a, budget) {
				return false
			}
		}
		return true
	}
	return false
}

@(private)
convert_val :: proc(l: ^Lower, v: Val, to: Type) -> Val {
	if v.t.base == to.base {
		return {v.slot, to}
	}
	n := cc(l, to)
	op := VM_CONVERT[to.base][v.t.base]
	slots: [16]i32
	for i in 0 ..< n {
		slots[i] = v.slot + i32(i)
	}
	if bits, ok := consts_of(l, slots[:n]); ok {
		for &b in bits {
			b = convert_const(b, op)
		}
		return {const_vec(l, bits), to}
	}
	s := alloc_slots(l, n)
	emit(l, op, n = n, dst = s, a = v.slot)
	return {s, to}
}

// A constant's conversion, made by the instruction's own lane function.
@(private)
convert_const :: proc(bits: u32, op: VM_Op) -> u32 {
	#partial switch op {
	case .I_To_F:
		return un_lane(bits, .I_To_F)
	case .U_To_F:
		return un_lane(bits, .U_To_F)
	case .B_To_F:
		return un_lane(bits, .B_To_F)
	case .F_To_I:
		return un_lane(bits, .F_To_I)
	case .F_To_U:
		return un_lane(bits, .F_To_U)
	case .F_To_B:
		return un_lane(bits, .F_To_B)
	case .I_To_B:
		return un_lane(bits, .I_To_B)
	}
	// Mov: ints, uints and bools share their bits.
	return bits
}

// Base conversions, [to][from]. Bools are 0 or 1 and ints and uints share
// their bits, so those move unchanged.
@(rodata)
VM_CONVERT := #partial [Base][Base]VM_Op {
	.Float = #partial {.Int = .I_To_F, .Uint = .U_To_F, .Bool = .B_To_F},
	.Int   = #partial {.Float = .F_To_I, .Uint = .Mov, .Bool = .Mov},
	.Uint  = #partial {.Float = .F_To_U, .Int = .Mov, .Bool = .Mov},
	.Bool  = #partial {.Float = .F_To_B, .Int = .I_To_B, .Uint = .I_To_B},
}

@(private)
binop_vm :: proc(l: ^Lower, op: Token_Kind, a, b: Val, result: Type) -> Val {
	ta, tb := a.t, b.t
	if is_matrix(ta) || is_matrix(tb) {
		if op == .Star && !is_scalar(ta) && !is_scalar(tb) {
			s := alloc_slots(l, cc(l, result))
			switch {
			case is_matrix(ta) && is_matrix(tb):
				emit(l, .Mat_Mul, n = int(ta.rows), k = int(ta.cols), dst = s, a = a.slot, b = b.slot, d = i32(tb.cols))
			case is_matrix(ta):
				emit(l, .Mat_Mul, n = int(ta.rows), k = int(ta.cols), dst = s, a = a.slot, b = b.slot, d = 1)
			case:
				emit(l, .Vec_Mat, n = int(tb.rows), k = int(tb.cols), dst = s, a = a.slot, b = b.slot)
			}
			return {s, result}
		}
	}
	vop := VM_BINOPS[op][ta.base]
	if op == .Eq_Eq || op == .Not_Eq {
		// Per component, then all (==) or any (!=).
		cn := cc(l, ta)
		cmp := alloc_slots(l, cn)
		emit(l, vop, n = cn, dst = cmp, a = a.slot, b = b.slot)
		if cn == 1 {
			return {cmp, T_BOOL}
		}
		s := alloc_slots(l, 1)
		emit(l, .All if op == .Eq_Eq else .Any, n = cn, dst = s, a = cmp)
		return {s, T_BOOL}
	}
	n := cc(l, result)
	s := alloc_slots(l, n)
	if vop == .F_Add || vop == .F_Sub || vop == .F_Mul || vop == .F_Div {
		k := (1 if cc(l, ta) == 1 && n > 1 else 0) | (2 if cc(l, tb) == 1 && n > 1 else 0)
		emit(l, vop, n = n, k = k, dst = s, a = a.slot, b = b.slot)
		return {s, result}
	}
	emit(l, vop, n = n, dst = s, a = widen(l, a, n), b = widen(l, b, n))
	return {s, result}
}

// The instruction for a binary operator, by its operands' base (after the
// checker's conversions both have the same one). Matrix products and the
// reduction of vector == and != are lowered by hand above; && and || are
// short-circuited before they get here.
@(rodata)
VM_BINOPS := #partial [Token_Kind][Base]VM_Op {
	.Plus    = #partial {.Float = .F_Add, .Int = .I_Add, .Uint = .I_Add},
	.Minus   = #partial {.Float = .F_Sub, .Int = .I_Sub, .Uint = .I_Sub},
	.Star    = #partial {.Float = .F_Mul, .Int = .I_Mul, .Uint = .I_Mul},
	.Slash   = #partial {.Float = .F_Div, .Int = .I_Div, .Uint = .U_Div},
	.Percent = #partial {.Int = .I_Rem, .Uint = .U_Rem},
	.Amp     = #partial {.Int = .Bit_And, .Uint = .Bit_And},
	.Pipe    = #partial {.Int = .Bit_Or, .Uint = .Bit_Or},
	.Caret   = #partial {.Int = .Bit_Xor, .Uint = .Bit_Xor},
	.Shl     = #partial {.Int = .Shl, .Uint = .Shl},
	.Shr     = #partial {.Int = .Shr_I, .Uint = .Shr_U},
	.Lt      = #partial {.Float = .F_Lt, .Int = .I_Lt, .Uint = .U_Lt},
	.Gt      = #partial {.Float = .F_Gt, .Int = .I_Gt, .Uint = .U_Gt},
	.Lt_Eq   = #partial {.Float = .F_Le, .Int = .I_Le, .Uint = .U_Le},
	.Gt_Eq   = #partial {.Float = .F_Ge, .Int = .I_Ge, .Uint = .U_Ge},
	.Eq_Eq   = #partial {.Float = .F_Eq, .Int = .I_Eq, .Uint = .I_Eq, .Bool = .I_Eq},
	.Not_Eq  = #partial {.Float = .F_Ne, .Int = .I_Ne, .Uint = .I_Ne, .Bool = .I_Ne},
	.Xor_Xor = #partial {.Bool = .I_Ne},
}

// ---- calls ------------------------------------------------------------------------------

@(private)
lower_handle_ref :: proc(l: ^Lower, id: Expr_Id) -> Oplat_Handle_Ref {
	if ref, ok := l.checked.oplat_handle_exprs[id]; ok {
		if ref.ptr_sym == 0 && ref.sym != 0 && l.u.syms[ref.sym].storage == .Param {
			return l.sym_handle[ref.sym]
		}
		return ref
	}
	if s := l.u.exprs[id].sym; s != 0 {
		return l.sym_handle[s]
	}
	return ABSENT_HANDLE_REF
}

@(private)
lower_user_call :: proc(l: ^Lower, id: Expr_Id) -> Val {
	u := l.u
	f := u.exprs[id].func
	args := args_of(u, id)
	ps := fparams(u, f)
	vals := make([]Val, len(args), context.temp_allocator)
	for &v in vals {
		v.slot = -1
	}
	lvs := make([]LV, len(args), context.temp_allocator)
	buf_lvs := make([]VM_Buf_LV, len(args), context.temp_allocator)
	is_buf_lv := make([]bool, len(args), context.temp_allocator)
	res_args := make([]i32, len(args), context.temp_allocator)
	handle_args := make([]Oplat_Handle_Ref, len(args), context.temp_allocator)
	any_arg_writes := false
	for a in args {
		if may_write(u, a) {
			any_arg_writes = true
			break
		}
	}
	for p, i in ps {
		t := ty(u, p.type)
		switch {
		case t.base == .Sampler:
			res_args[i] = l.sym_chan[u.exprs[args[i]].sym]
		case t.base == .Image:
			res_args[i] = l.sym_img[u.exprs[args[i]].sym]
		case is_handle(t):
			handle_args[i] = lower_handle_ref(l, args[i])
		case p.qual == .In:
			mark := l.next_slot
			v := lower_expr(l, args[i])
			for k in i + 1 ..< len(args) {
				if may_write(u, args[k]) {
					v = snapshot_val(l, v, mark)
					break
				}
			}
			vals[i] = v
		case:
			if bp, is_buf := buf_path(u, args[i]); is_buf {
				buf_lvs[i] = lower_buf_lvalue(l, bp)
				is_buf_lv[i] = true
				if p.qual == .Inout && any_arg_writes {
					vals[i] = load_buf_lv(l, buf_lvs[i])
				}
			} else {
				mark := l.next_slot
				lvs[i] = lower_lvalue(l, args[i])
				if p.qual == .Inout && any_arg_writes {
					v := load_lv(l, lvs[i])
					for k in i + 1 ..< len(args) {
						if may_write(u, args[k]) {
							v = snapshot_val(l, v, mark)
							break
						}
					}
					vals[i] = v
				}
			}
		}
	}
	return inline_call(l, f, vals, lvs, res_args, buf_lvs, is_buf_lv, handle_args)
}

// Components of `v` converted to `base`, as slots.
@(private)
flatten :: proc(l: ^Lower, v: Val, base: Base, out: ^[dynamic]i32) {
	n := cc(l, v.t)
	conv := v
	if v.t.base != base {
		conv = convert_val(l, v, with_base(v.t, base))
	}
	for i in 0 ..< n {
		append(out, conv.slot + i32(i))
	}
}

@(private)
lower_constructor :: proc(l: ^Lower, id: Expr_Id) -> Val {
	u := l.u
	t := expr_type(u, id)
	args := args_of(u, id)
	vals := make([]Val, len(args), context.temp_allocator)
	// Each argument's instruction when it was made for this constructor
	// alone (producer), and where its components start in the result.
	made := make([]int, len(args), context.temp_allocator)
	start := make([]int, len(args), context.temp_allocator)
	for a, i in args {
		mark := l.next_slot
		v := lower_expr(l, a)
		for k in i + 1 ..< len(args) {
			if may_write(u, args[k]) {
				v = snapshot_val(l, v, mark)
				break
			}
		}
		vals[i] = v
		made[i] = producer(l, vals[i], mark)
	}
	n := cc(l, t)
	// Each component's source slot.
	comps := make([dynamic]i32, 0, n, context.temp_allocator)
	whole := t.array > 0 || t.base == .Struct
	splat := false
	// Each argument's components are consecutive in the result (not a
	// matrix's diagonal or a matrix resized).
	in_order := true
	switch {
	case whole:
		for v, i in vals {
			start[i] = len(comps)
			for k in 0 ..< cc(l, v.t) {
				append(&comps, v.slot + i32(k))
			}
		}
	case len(vals) == 1 && is_matrix(t) && is_matrix(vals[0].t):
		in_order = false
		v := vals[0]
		one := const_val(l, .Float, 1).slot
		zero := const_val(l, .Float, 0).slot
		for c in 0 ..< int(t.cols) {
			for r in 0 ..< int(t.rows) {
				if c < int(v.t.cols) && r < int(v.t.rows) {
					append(&comps, v.slot + i32(c * int(v.t.rows) + r))
				} else {
					append(&comps, one if c == r else zero)
				}
			}
		}
	case len(vals) == 1 && is_scalar(vals[0].t):
		sv := convert_val(l, vals[0], scalar_of(t))
		if !is_matrix(t) {
			splat = true
			for _ in 0 ..< n {
				append(&comps, sv.slot)
			}
			break
		}
		in_order = false
		zero := const_val(l, .Float, 0).slot
		for c in 0 ..< int(t.cols) {
			for r in 0 ..< int(t.rows) {
				append(&comps, sv.slot if c == r else zero)
			}
		}
	case:
		for v, i in vals {
			start[i] = len(comps)
			mark := l.next_slot
			flatten(l, v, t.base, &comps)
			if v.t.base != t.base {
				// Converted: the conversion made it.
				made[i] = producer(l, {comps[start[i]], with_base(v.t, t.base)}, mark)
			}
		}
	}
	// Of constants: a constant, written once per run.
	if bits, ok := consts_of(l, comps[:n]); ok {
		return {const_vec(l, bits), t}
	}
	s := alloc_slots(l, n)
	if splat {
		emit(l, .Splat, n = n, dst = s, a = comps[0])
		return {s, t}
	}
	// An argument made for this constructor is made in place; the others'
	// components are moved there.
	placed := make([]bool, n, context.temp_allocator)
	if in_order {
		for v, i in vals {
			k := cc(l, v.t)
			if made[i] < 0 || start[i] + k > n {
				continue
			}
			l.code[made[i]].dst = s + i32(start[i])
			for j in start[i] ..< start[i] + k {
				placed[j] = true
			}
		}
	}
	if whole {
		for v, i in vals {
			if !placed[start[i]] {
				emit(l, .Mov, n = cc(l, v.t), dst = s + i32(start[i]), a = v.slot)
			}
		}
		return {s, t}
	}
	for i := 0; i < n; {
		if placed[i] {
			i += 1
			continue
		}
		end := i
		for end < n && !placed[end] {
			end += 1
		}
		gather(l, s + i32(i), comps[i:end])
		i = end
	}
	return {s, t}
}

// Copies these slots into consecutive slots from dst, up to four per
// instruction.
@(private)
gather :: proc(l: ^Lower, dst: i32, srcs: []i32) {
	for first := 0; first < len(srcs); first += 4 {
		k := min(len(srcs) - first, 4)
		src: [4]i32
		copy(src[:], srcs[first:][:k])
		emit(l, .Gather, n = k, dst = dst + i32(first), a = src[0], b = src[1], c = src[2], d = src[3])
	}
}

// Whether `v` was made after slot `mark` and is no constant: a temporary
// nothing else reads (or a variable of a call that has ended), which its
// consumer can keep instead of copying.
@(private)
owned :: proc(l: ^Lower, v: Val, mark: i32) -> bool {
	_, is_const := slot_const(l, v.slot)
	return v.slot >= mark && !is_const
}

// Copies `v` into fresh slots when it is a mutable variable/global slot that
// a subsequent sibling expression could overwrite before `v` is consumed.
@(private)
snapshot_val :: proc(l: ^Lower, v: Val, mark: i32) -> Val {
	if owned(l, v, mark) || v.slot < l.globals[0] {
		return v
	}
	if _, is_const := slot_const(l, v.slot); is_const {
		return v
	}
	n := cc(l, v.t)
	s := alloc_slots(l, n)
	emit(l, .Mov, n = n, dst = s, a = v.slot)
	return {s, v.t}
}

// The instruction that has just made `v`, owned: the last one, writing
// every lane of v's slots, which are the last allocated (so v is not part
// of a larger value). It can write where the value is going instead (-1:
// none).
@(private)
producer :: proc(l: ^Lower, v: Val, mark: i32) -> int {
	i := len(l.code) - 1
	n := cc(l, v.t)
	if i < 0 || !owned(l, v, mark) || l.code[i].dst != v.slot || v.slot + i32(n) != l.next_slot || l.code[i].op in MASKED_OPS {
		return -1
	}
	if (l.code[i].op == .Gather || l.code[i].op == .Mov) && int(l.code[i].n) != n {
		return -1
	}
	return i
}

// Instructions whose dst is not a value they make whole: masked stores,
// masks and jumps.
@(private)
MASKED_OPS :: bit_set[VM_Op;u128]{.Nop, .Store, .Store_Zero, .Store_Dyn, .Store_Buf, .Store_Shared, .Image_Store, .Barrier, .Mask_Copy, .Mask_Cond, .Mask_Restore, .Mask_Or, .Mask_Clear, .Mask_Kill, .Jump, .Jump_If_None}

// A run of registers.
@(private)
Slots :: struct {
	start, n: i32,
}

// The registers an instruction writes and, when `pure` (an op that reads
// only its operand registers and writes only its own: no masks, jumps,
// samplers, neighbour lanes or dynamic offsets), the ones it reads, as
// execute reads them.
@(private)
instr_slots :: proc(in_: Instr) -> (writes: Slots, reads: [4]Slots, pure: bool) {
	n, k := i32(in_.n), i32(in_.k)
	a, b, c, d := in_.a, in_.b, in_.c, in_.d
	writes = {in_.dst, n}
	pure = true
	#partial switch in_.op {
	case .Mov, .F_Neg, .I_Neg, .Bit_Not, .B_Not, .F_To_I, .F_To_U, .I_To_F, .U_To_F, .B_To_F, .F_To_B, .I_To_B, .F_Fn1, .I_Fn1, .Normalize:
		reads[0] = {a, n}
	case .Splat:
		reads[0] = {a, 1}
	case .Gather:
		ops := [4]i32{a, b, c, d}
		for i in 0 ..< n {
			reads[i] = {ops[i], 1}
		}
	case .F_Add, .F_Sub, .F_Mul, .F_Div:
		// k: a scalar operand (1: a, 2: b).
		reads[0] = {a, 1 if k & 1 != 0 else n}
		reads[1] = {b, 1 if k & 2 != 0 else n}
	case .I_Add, .I_Sub, .I_Mul, .I_Div, .U_Div, .I_Rem, .U_Rem, .Bit_And, .Bit_Or, .Bit_Xor, .Shl, .Shr_I, .Shr_U, .F_Lt, .F_Le, .F_Gt, .F_Ge, .F_Eq, .F_Ne, .I_Lt, .I_Le, .I_Gt, .I_Ge, .U_Lt, .U_Le, .U_Gt, .U_Ge, .I_Eq, .I_Ne, .B_And, .B_Or, .F_Fn2, .I_Fn2, .U_Fn2, .Reflect:
		reads[0], reads[1] = {a, n}, {b, n}
	case .Select:
		reads[0], reads[1], reads[2] = {a, n}, {b, n}, {c, 1 if k == 1 else n}
	case .F_Fn3, .I_Fn3, .U_Fn3, .Faceforward:
		reads[0], reads[1], reads[2] = {a, n}, {b, n}, {c, n}
	case .Refract:
		reads[0], reads[1], reads[2] = {a, n}, {b, n}, {c, 1}
	case .All, .Any, .Length:
		reads[0], writes.n = {a, n}, 1
	case .Dot, .Distance:
		reads[0], reads[1], writes.n = {a, n}, {b, n}, 1
	case .Cross:
		reads[0], reads[1], writes.n = {a, 3}, {b, 3}, 3
	case .Mat_Mul:
		reads[0], reads[1], writes.n = {a, n * k}, {b, k * d}, n * d
	case .Vec_Mat:
		reads[0], reads[1], writes.n = {a, n}, {b, n * k}, k
	case .Transpose:
		reads[0], writes.n = {a, n * k}, n * k
	case .Outer:
		reads[0], reads[1], writes.n = {a, n}, {b, k}, n * k
	case .Determinant:
		reads[0], writes.n = {a, k * k}, 1
	case .Inverse:
		reads[0], writes.n = {a, k * k}, k * k
	case .Texture_Size:
		// The run's channel sizes at lod a (n: 2, or 3 with the layers): no
		// sampler.
		reads[0] = {a, 1}
	case .Load_Buf:
		// Read-only buffers do not change during a run; writable ones can.
		if d != 0 {
			pure = false
		} else {
			reads[0] = {a, 1}
		}
	case .Image_Size:
		writes.n = 2
	case .Texture, .Texture_Bias, .Texel_Fetch, .Image_Load:
		writes.n, pure = 4, false
	case .Atomic_Shared, .Atomic_Buf:
		writes.n, pure = 1, false
	case .Store, .Store_Zero, .Store_Dyn, .Load_Dyn, .Load_Shared, .Deriv_X, .Deriv_Y, .Fwidth:
		pure = false
	case:
		// Masks, jumps, Store_Buf, Store_Shared, Image_Store, Barrier and Nop write no registers.
		writes.n, pure = 0, false
	}
	return
}

// Moves the instructions whose result is the same in every lane and batch
// to the front of the code (Program.init_len), which runner_begin runs once
// per run: a pure op that reads only constants, uniforms and such results,
// writing registers nothing else writes. Temporaries run in every lane
// whatever the masks, and integer ops cannot trap, so moving one out of a
// loop or a branch gives what it gave there. Jumps in the rest are
// renumbered.
@(private)
hoist_uniform :: proc(p: ^Program, blocks: []Slots = nil) {
	// Writers per register, 2 for many: the run's constants, uniforms and
	// inputs, and every instruction.
	writers := make([]u8, p.num_slots, context.temp_allocator)
	add :: proc(writers: []u8, s: Slots) {
		for i in s.start ..< s.start + s.n {
			writers[i] = min(writers[i], 1) + 1
		}
	}
	for c in p.consts {
		add(writers, {i32(c[0]), 1})
	}
	for f in p.fills {
		add(writers, {f.slot, 1})
	}
	for v in p.inputs {
		add(writers, {v.slot, v.n})
	}
	block_of: []i32
	if len(blocks) > 0 {
		for in_ in p.code {
			if in_.op == .Store_Dyn {
				block_of = make([]i32, p.num_slots, context.temp_allocator)
				for b, bi in blocks {
					for k in 0 ..< b.n {
						block_of[b.start + k] = i32(bi)
					}
				}
				break
			}
		}
	}
	for in_ in p.code {
		if in_.op == .Store_Dyn && len(block_of) > 0 {
			add(writers, blocks[block_of[in_.dst]])
			continue
		}
		w, _, _ := instr_slots(in_)
		add(writers, w)
	}
	uniform := make([]bool, p.num_slots, context.temp_allocator)
	for c in p.consts {
		uniform[c[0]] = writers[c[0]] == 1
	}
	for f in p.fills {
		uniform[f.slot] = writers[f.slot] == 1
	}
	for v in p.inputs {
		if v.kind == .Instance_ID {
			for s in v.slot ..< v.slot + v.n {
				uniform[s] = writers[s] == 1
			}
		}
	}
	hoisted := make([]bool, len(p.code), context.temp_allocator)
	count := 0
	next: for in_, i in p.code {
		w, reads, pure := instr_slots(in_)
		if !pure {
			continue
		}
		for s in w.start ..< w.start + w.n {
			if writers[s] != 1 {
				continue next
			}
		}
		for r in reads {
			for s in r.start ..< r.start + r.n {
				if !uniform[s] {
					continue next
				}
			}
		}
		for s in w.start ..< w.start + w.n {
			uniform[s] = true
		}
		hoisted[i] = true
		count += 1
	}
	if count == 0 {
		return
	}
	// Each instruction's index among the rest (a jump may target the end).
	rest := make([]i32, len(p.code) + 1, context.temp_allocator)
	in_rest := i32(0)
	for h, i in hoisted {
		rest[i] = in_rest
		in_rest += 0 if h else 1
	}
	rest[len(p.code)] = in_rest
	old := make([]Instr, len(p.code), context.temp_allocator)
	copy(old, p.code)
	front, back := 0, count
	for in_, i in old {
		if hoisted[i] {
			p.code[front] = in_
			front += 1
			continue
		}
		p.code[back] = in_
		if in_.op == .Jump || in_.op == .Jump_If_None {
			p.code[back].a = rest[in_.a]
		}
		back += 1
	}
	p.init_len = count
}

@(private)
dce_set :: #force_inline proc(bits: []u64, slot: i32) {
	u := uint(slot)
	bits[u >> 6] |= u64(1) << (u & 63)
}

@(private)
dce_clear :: #force_inline proc(bits: []u64, slot: i32) {
	u := uint(slot)
	bits[u >> 6] &~= u64(1) << (u & 63)
}

@(private)
dce_test :: #force_inline proc(bits: []u64, slot: i32) -> bool {
	u := uint(slot)
	return (bits[u >> 6] & (u64(1) << (u & 63))) != 0
}

@(private)
dce_set_range :: #force_inline proc(bits: []u64, s: Slots) {
	for i in s.start ..< s.start + s.n {
		dce_set(bits, i)
	}
}

@(private)
dce_clear_range :: #force_inline proc(bits: []u64, s: Slots) {
	for i in s.start ..< s.start + s.n {
		dce_clear(bits, i)
	}
}

@(private)
dce_any_live :: #force_inline proc(bits: []u64, s: Slots) -> bool {
	for i in s.start ..< s.start + s.n {
		if dce_test(bits, i) {
			return true
		}
	}
	return false
}

@(private)
Comp_Mask :: [4]u64

@(private)
comp_get :: #force_inline proc(m: Comp_Mask, k: int) -> bool {
	return (m[uint(k) >> 6] & (u64(1) << (uint(k) & 63))) != 0
}

@(private)
comp_set :: #force_inline proc(m: ^Comp_Mask, k: int) {
	m[uint(k) >> 6] |= u64(1) << (uint(k) & 63)
}

// Returns the slots written and read by `in_` for operations that do not
// split componentwise or access dynamically indexed blocks.
@(private)
instr_whole_rw :: proc(in_: Instr) -> (writes: Slots, reads: [4]Slots) {
	n := i32(in_.n)
	#partial switch in_.op {
	case .Deriv_X, .Deriv_Y, .Fwidth:
		return {in_.dst, n}, {{in_.a, n}, {}, {}, {}}
	case .Image_Load:
		return {in_.dst, 4}, {{in_.a, 2}, {}, {}, {}}
	case .Load_Shared:
		if in_.k != 0 {
			reads[0] = {in_.a, 1}
		}
		return {in_.dst, n}, reads
	}
	w, r, _ := instr_slots(in_)
	return w, r
}

// Backward transfer for a single instruction during dead-code elimination.
@(private)
dce_transfer :: proc(in_: Instr, live: []u64, block_of: []i32, blocks: []Slots) -> (keep: bool, split: Comp_Mask) {
	n := i32(in_.n)
	#partial switch in_.op {
	case .Nop:
		return false, {}
	case .Barrier, .Mask_Copy, .Mask_Restore, .Mask_Or, .Mask_Clear, .Mask_Kill, .Jump, .Jump_If_None:
		return true, {}
	case .Mask_Cond:
		dce_set(live, in_.b)
		return true, {}
	case .Store_Buf:
		dce_set(live, in_.a)
		dce_set_range(live, {in_.b, n})
		return true, {}
	case .Image_Store:
		dce_set_range(live, {in_.a, 2})
		dce_set_range(live, {in_.b, 4})
		return true, {}
	case .Store_Shared:
		dce_set_range(live, {in_.a, n})
		if in_.k != 0 {
			dce_set(live, in_.b)
		}
		return true, {}
	case .Atomic_Shared, .Atomic_Buf:
		dce_clear(live, in_.dst)
		dce_set(live, in_.a)
		dce_set(live, in_.b)
		dce_set(live, in_.c)
		return true, {}
	case .Texture, .Texture_Bias, .Texel_Fetch:
		dce_clear_range(live, {in_.dst, 4})
		dce_set_range(live, {in_.a, n})
		dce_set(live, in_.b)
		return true, {}
	case .Mov:
		for k in 0 ..< int(in_.n) {
			if dce_test(live, in_.dst + i32(k)) {
				comp_set(&split, k)
			}
		}
		if split == {} {
			return false, {}
		}
		for k in 0 ..< int(in_.n) {
			if comp_get(split, k) {
				dce_clear(live, in_.dst + i32(k))
			}
		}
		for k in 0 ..< int(in_.n) {
			if comp_get(split, k) {
				dce_set(live, in_.a + i32(k))
			}
		}
		return true, split
	case .Gather:
		ops := [4]i32{in_.a, in_.b, in_.c, in_.d}
		for k in 0 ..< int(in_.n) {
			if dce_test(live, in_.dst + i32(k)) {
				comp_set(&split, k)
			}
		}
		if split == {} {
			return false, {}
		}
		for k in 0 ..< int(in_.n) {
			if comp_get(split, k) {
				dce_clear(live, in_.dst + i32(k))
			}
		}
		for k in 0 ..< int(in_.n) {
			if comp_get(split, k) {
				dce_set(live, ops[k])
			}
		}
		return true, split
	case .Splat, .Load_Buf:
		for k in 0 ..< int(in_.n) {
			if dce_test(live, in_.dst + i32(k)) {
				comp_set(&split, k)
			}
		}
		if split == {} {
			return false, {}
		}
		for k in 0 ..< int(in_.n) {
			if comp_get(split, k) {
				dce_clear(live, in_.dst + i32(k))
			}
		}
		dce_set(live, in_.a)
		return true, split
	case .Store:
		for k in 0 ..< int(in_.n) {
			if dce_test(live, in_.dst + i32(k)) {
				comp_set(&split, k)
			}
		}
		if split == {} {
			return false, {}
		}
		for k in 0 ..< int(in_.n) {
			if comp_get(split, k) {
				dce_set(live, in_.a + i32(k))
			}
		}
		return true, split
	case .Store_Zero:
		for k in 0 ..< int(in_.n) {
			if dce_test(live, in_.dst + i32(k)) {
				comp_set(&split, k)
			}
		}
		return split != {}, split
	case .Load_Dyn:
		if !dce_any_live(live, {in_.dst, n}) {
			return false, {}
		}
		dce_clear_range(live, {in_.dst, n})
		dce_set_range(live, blocks[block_of[in_.a]])
		dce_set(live, in_.b)
		return true, {}
	case .Store_Dyn:
		blk := blocks[block_of[in_.dst]]
		if !dce_any_live(live, blk) {
			return false, {}
		}
		dce_set_range(live, {in_.a, n})
		dce_set(live, in_.b)
		return true, {}
	}
	w, reads := instr_whole_rw(in_)
	if !dce_any_live(live, w) {
		return false, {}
	}
	dce_clear_range(live, w)
	for r in reads {
		if r.n > 0 {
			dce_set_range(live, r)
		}
	}
	return true, {}
}

// Backward-liveness dead-code elimination across the CFG: removes dead
// computations, splits componentwise copies/stores/gathers to only their live
// components, and trims Load_Buf spans to [lo, hi] of live components while
// preserving side effects, derivatives, samplers and dynamic array blocks.
@(private)
dce_program :: proc(p: ^Program, blocks: []Slots) {
	n_code := len(p.code)
	if n_code == 0 || p.num_slots == 0 {
		return
	}
	heap := runtime.default_allocator()
	block_of := make([]i32, p.num_slots, heap)
	defer delete(block_of, heap)
	for b, bi in blocks {
		for k in 0 ..< b.n {
			block_of[b.start + k] = i32(bi)
		}
	}

	bb_start := make([]bool, n_code + 1, heap)
	defer delete(bb_start, heap)
	bb_start[0] = true
	for in_, pc in p.code {
		if in_.op == .Jump || in_.op == .Jump_If_None {
			if in_.a >= 0 && int(in_.a) <= n_code {
				bb_start[in_.a] = true
			}
			if pc + 1 < n_code {
				bb_start[pc + 1] = true
			}
		}
	}

	pc_to_bb := make([]i32, n_code + 1, heap)
	defer delete(pc_to_bb, heap)
	n_bb := 0
	for pc in 0 ..< n_code {
		if bb_start[pc] {
			n_bb += 1
		}
		pc_to_bb[pc] = i32(n_bb - 1)
	}
	exit_bb := i32(n_bb)
	pc_to_bb[n_code] = exit_bb

	bb_meta := make([][4]i32, n_bb, heap)
	defer delete(bb_meta, heap)
	bi := 0
	for pc := 0; pc < n_code; {
		end := pc + 1
		for end < n_code && !bb_start[end] {
			end += 1
		}
		last := p.code[end - 1]
		s0 := i32(bi + 1)
		s1 := i32(-1)
		#partial switch last.op {
		case .Jump:
			s0 = pc_to_bb[last.a] if last.a >= 0 && int(last.a) <= n_code else exit_bb
		case .Jump_If_None:
			s1 = pc_to_bb[last.a] if last.a >= 0 && int(last.a) <= n_code else exit_bb
		}
		bb_meta[bi] = {i32(pc), i32(end), s0, s1}
		bi += 1
		pc = end
	}

	n_words := (p.num_slots + 63) / 64
	live_in := make([]u64, (n_bb + 1) * n_words, heap)
	defer delete(live_in, heap)
	live := make([]u64, n_words, heap)
	defer delete(live, heap)

	exit_in := live_in[n_bb * n_words:]
	for v in p.outputs {
		dce_set_range(exit_in, {v.slot, v.n})
	}

	for {
		changed := false
		for b := n_bb - 1; b >= 0; b -= 1 {
			s0, s1 := int(bb_meta[b][2]), int(bb_meta[b][3])
			s0_base := s0 * n_words
			if s1 >= 0 {
				s1_base := s1 * n_words
				for w in 0 ..< n_words {
					live[w] = live_in[s0_base + w] | live_in[s1_base + w]
				}
			} else {
				copy(live, live_in[s0_base : s0_base + n_words])
			}
			first, end := int(bb_meta[b][0]), int(bb_meta[b][1])
			for pc := end - 1; pc >= first; pc -= 1 {
				_, _ = dce_transfer(p.code[pc], live, block_of, blocks)
			}
			base := b * n_words
			for w in 0 ..< n_words {
				if live[w] != live_in[base + w] {
					live_in[base + w] = live[w]
					changed = true
				}
			}
		}
		if !changed {
			break
		}
	}

	keep := make([]bool, n_code, heap)
	defer delete(keep, heap)
	splits := make([]Comp_Mask, n_code, heap)
	defer delete(splits, heap)
	changed := false
	for b in 0 ..< n_bb {
		s0, s1 := int(bb_meta[b][2]), int(bb_meta[b][3])
		s0_base := s0 * n_words
		if s1 >= 0 {
			s1_base := s1 * n_words
			for w in 0 ..< n_words {
				live[w] = live_in[s0_base + w] | live_in[s1_base + w]
			}
		} else {
			copy(live, live_in[s0_base : s0_base + n_words])
		}
		first, end := int(bb_meta[b][0]), int(bb_meta[b][1])
		for pc := end - 1; pc >= first; pc -= 1 {
			k, sp := dce_transfer(p.code[pc], live, block_of, blocks)
			keep[pc] = k
			splits[pc] = sp
			if !k {
				changed = true
			} else if p.code[pc].op == .Mov || p.code[pc].op == .Gather || p.code[pc].op == .Splat || p.code[pc].op == .Load_Buf || p.code[pc].op == .Store || p.code[pc].op == .Store_Zero {
				for c in 0 ..< int(p.code[pc].n) {
					if !comp_get(sp, c) {
						changed = true
						break
					}
				}
			}
		}
	}
	if !changed {
		return
	}

	new_code := make([dynamic]Instr, 0, n_code, heap)
	defer delete(new_code)
	remap := make([]i32, n_code + 1, heap)
	defer delete(remap, heap)
	for in_, pc in p.code {
		remap[pc] = i32(len(new_code))
		if !keep[pc] {
			continue
		}
		sp := splits[pc]
		n := int(in_.n)
		#partial switch in_.op {
		case .Mov, .Splat, .Store, .Store_Zero:
			for k := 0; k < n; {
				if !comp_get(sp, k) {
					k += 1
					continue
				}
				k1 := k
				for k1 + 1 < n && comp_get(sp, k1 + 1) {
					k1 += 1
				}
				emitted := in_
				emitted.n = u8(k1 - k + 1)
				emitted.dst += i32(k)
				if in_.op == .Mov || in_.op == .Store {
					emitted.a += i32(k)
				}
				append(&new_code, emitted)
				k = k1 + 1
			}
		case .Gather:
			ops := [4]i32{in_.a, in_.b, in_.c, in_.d}
			for k := 0; k < n; {
				if !comp_get(sp, k) {
					k += 1
					continue
				}
				k1 := k
				for k1 + 1 < n && comp_get(sp, k1 + 1) {
					k1 += 1
				}
				cnt := k1 - k + 1
				if cnt == 1 {
					append(&new_code, Instr{op = .Mov, n = 1, dst = in_.dst + i32(k), a = ops[k]})
				} else {
					g := Instr{op = .Gather, n = u8(cnt), dst = in_.dst + i32(k), a = ops[k], b = ops[k + 1]}
					if cnt >= 3 {
						g.c = ops[k + 2]
					}
					if cnt == 4 {
						g.d = ops[k + 3]
					}
					append(&new_code, g)
				}
				k = k1 + 1
			}
		case .Load_Buf:
			lo, hi := -1, -1
			for k in 0 ..< n {
				if comp_get(sp, k) {
					if lo < 0 {
						lo = k
					}
					hi = k
				}
			}
			emitted := in_
			emitted.dst += i32(lo)
			emitted.c = i32(u32(in_.c) + u32(lo))
			emitted.n = u8(hi - lo + 1)
			append(&new_code, emitted)
		case:
			append(&new_code, in_)
		}
	}
	remap[n_code] = i32(len(new_code))
	for &in_ in new_code {
		if in_.op == .Jump || in_.op == .Jump_If_None {
			in_.a = remap[in_.a]
		}
	}
	if len(new_code) <= len(p.code) {
		copy(p.code[:len(new_code)], new_code[:])
		p.code = p.code[:len(new_code)]
	} else {
		out_code := make([]Instr, len(new_code))
		copy(out_code, new_code[:])
		p.code = out_code
	}
}

// Drops dead constants, uniform fills and stage/builtin inputs that nothing in
// `p.code` or `p.outputs` reads.
@(private)
prune_program_io :: proc(p: ^Program, blocks: []Slots) {
	if p.num_slots == 0 {
		p.consts = nil
		p.fills = nil
		p.inputs = nil
		return
	}
	heap := runtime.default_allocator()
	block_of := make([]i32, p.num_slots, heap)
	defer delete(block_of, heap)
	for b, bi in blocks {
		for k in 0 ..< b.n {
			block_of[b.start + k] = i32(bi)
		}
	}
	slot_read := make([]bool, p.num_slots, heap)
	defer delete(slot_read, heap)
	mark :: proc(used: []bool, s: Slots) {
		for i in s.start ..< s.start + s.n {
			used[i] = true
		}
	}
	for v in p.outputs {
		mark(slot_read, {v.slot, v.n})
	}
	for in_ in p.code {
		n := i32(in_.n)
		#partial switch in_.op {
		case .Barrier, .Mask_Copy, .Mask_Restore, .Mask_Or, .Mask_Clear, .Mask_Kill, .Jump, .Jump_If_None, .Nop, .Store_Zero:
		case .Mask_Cond:
			slot_read[in_.b] = true
		case .Store:
			mark(slot_read, {in_.a, n})
		case .Store_Buf:
			slot_read[in_.a] = true
			mark(slot_read, {in_.b, n})
		case .Image_Store:
			mark(slot_read, {in_.a, 2})
			mark(slot_read, {in_.b, 4})
		case .Store_Shared:
			mark(slot_read, {in_.a, n})
			if in_.k != 0 {
				slot_read[in_.b] = true
			}
		case .Atomic_Shared, .Atomic_Buf:
			slot_read[in_.a] = true
			slot_read[in_.b] = true
			slot_read[in_.c] = true
		case .Texture, .Texture_Bias, .Texel_Fetch:
			mark(slot_read, {in_.a, n})
			slot_read[in_.b] = true
		case .Load_Dyn:
			mark(slot_read, blocks[block_of[in_.a]])
			slot_read[in_.b] = true
		case .Store_Dyn:
			mark(slot_read, {in_.a, n})
			slot_read[in_.b] = true
		case .Load_Buf:
			slot_read[in_.a] = true
		case:
			_, reads := instr_whole_rw(in_)
			for r in reads {
				if r.n > 0 {
					mark(slot_read, r)
				}
			}
		}
	}

	out_c := 0
	for c in p.consts {
		if slot_read[c[0]] {
			p.consts[out_c] = c
			out_c += 1
		}
	}
	p.consts = p.consts[:out_c]

	out_f := 0
	for f in p.fills {
		if slot_read[f.slot] {
			p.fills[out_f] = f
			out_f += 1
		}
	}
	p.fills = p.fills[:out_f]

	out_i := 0
	for v in p.inputs {
		live := false
		for k in 0 ..< v.n {
			if slot_read[v.slot + k] {
				live = true
				break
			}
		}
		if live {
			p.inputs[out_i] = v
			out_i += 1
		}
	}
	p.inputs = p.inputs[:out_i]
}

// Rebuilds minimal contiguous register blocks after DCE so dead fields in
// local structs/arrays no longer keep sibling fields pinned together, while
// keeping every multi-slot operand/output and Load_Dyn/Store_Dyn block intact.
@(private)
rebuild_blocks :: proc(p: ^Program, orig_blocks: []Slots) -> []Slots {
	heap := runtime.default_allocator()
	if p.num_slots == 0 {
		return make([]Slots, 0, heap)
	}
	block_of := make([]i32, p.num_slots, heap)
	defer delete(block_of, heap)
	for b, bi in orig_blocks {
		for k in 0 ..< b.n {
			block_of[b.start + k] = i32(bi)
		}
	}
	join := make([]bool, p.num_slots, heap)
	defer delete(join, heap)
	keep_contiguous :: proc(join: []bool, s: Slots) {
		for i in s.start ..< s.start + s.n - 1 {
			join[i] = true
		}
	}
	for v in p.inputs {
		keep_contiguous(join, {v.slot, v.n})
	}
	for v in p.outputs {
		keep_contiguous(join, {v.slot, v.n})
	}
	for in_ in p.code {
		n := i32(in_.n)
		#partial switch in_.op {
		case .Barrier, .Mask_Copy, .Mask_Restore, .Mask_Or, .Mask_Clear, .Mask_Kill, .Jump, .Jump_If_None, .Nop, .Mask_Cond:
		case .Store_Zero:
			keep_contiguous(join, {in_.dst, n})
		case .Store:
			keep_contiguous(join, {in_.dst, n})
			keep_contiguous(join, {in_.a, n})
		case .Store_Buf:
			keep_contiguous(join, {in_.b, n})
		case .Image_Store:
			keep_contiguous(join, {in_.a, 2})
			keep_contiguous(join, {in_.b, 4})
		case .Store_Shared:
			keep_contiguous(join, {in_.a, n})
		case .Atomic_Shared, .Atomic_Buf:
		case .Texture, .Texture_Bias, .Texel_Fetch:
			keep_contiguous(join, {in_.dst, 4})
			keep_contiguous(join, {in_.a, n})
		case .Load_Dyn:
			keep_contiguous(join, {in_.dst, n})
			keep_contiguous(join, orig_blocks[block_of[in_.a]])
		case .Store_Dyn:
			keep_contiguous(join, orig_blocks[block_of[in_.dst]])
			keep_contiguous(join, {in_.a, n})
		case .Load_Buf:
			keep_contiguous(join, {in_.dst, n})
		case:
			w, reads := instr_whole_rw(in_)
			if w.n > 0 {
				keep_contiguous(join, w)
			}
			for r in reads {
				if r.n > 0 {
					keep_contiguous(join, r)
				}
			}
		}
	}
	new_blocks := make([dynamic]Slots, 0, len(orig_blocks), heap)
	for s := 0; s < p.num_slots; {
		end := s
		for end < p.num_slots - 1 && join[end] {
			end += 1
		}
		append(&new_blocks, Slots{i32(s), i32(end - s + 1)})
		s = end + 1
	}
	return new_blocks[:]
}

// Pointers to the register-slot fields in `in_` (excluding mask indices,
// jump targets, buffer strides/offsets and matrix column counts).
@(private)
instr_reg_fields :: proc(in_: ^Instr) -> (ptrs: [5]^i32, count: int) {
	switch in_.op {
	case .Nop, .Barrier, .Mask_Copy, .Mask_Restore, .Mask_Or, .Mask_Clear, .Mask_Kill, .Jump, .Jump_If_None:
		return {}, 0
	case .Mask_Cond:
		return {&in_.b, nil, nil, nil, nil}, 1
	case .Store_Zero, .Image_Size:
		return {&in_.dst, nil, nil, nil, nil}, 1
	case .Load_Shared:
		return {&in_.dst, &in_.a, nil, nil, nil}, 2 if in_.k != 0 else 1
	case .Store_Shared:
		return {&in_.a, &in_.b, nil, nil, nil}, 2 if in_.k != 0 else 1
	case .Store_Buf, .Image_Store:
		return {&in_.a, &in_.b, nil, nil, nil}, 2
	case .Mov, .Splat, .Store, .F_Neg, .I_Neg, .B_Not, .Bit_Not,
	     .F_To_I, .F_To_U, .I_To_F, .U_To_F, .B_To_F, .F_To_B, .I_To_B,
	     .All, .Any, .F_Fn1, .I_Fn1, .Length, .Normalize,
	     .Transpose, .Determinant, .Inverse,
	     .Deriv_X, .Deriv_Y, .Fwidth, .Texture_Size, .Load_Buf, .Image_Load:
		return {&in_.dst, &in_.a, nil, nil, nil}, 2
	case .Load_Dyn, .Store_Dyn,
	     .F_Add, .F_Sub, .F_Mul, .F_Div,
	     .I_Add, .I_Sub, .I_Mul, .I_Div, .U_Div, .I_Rem, .U_Rem,
	     .F_Lt, .F_Le, .F_Gt, .F_Ge, .F_Eq, .F_Ne,
	     .I_Lt, .I_Le, .I_Gt, .I_Ge, .U_Lt, .U_Le, .U_Gt, .U_Ge,
	     .I_Eq, .I_Ne, .B_And, .B_Or,
	     .Bit_And, .Bit_Or, .Bit_Xor, .Shl, .Shr_I, .Shr_U,
	     .F_Fn2, .I_Fn2, .U_Fn2,
	     .Dot, .Distance, .Cross, .Reflect,
	     .Mat_Mul, .Vec_Mat, .Outer,
	     .Texture, .Texture_Bias, .Texel_Fetch:
		return {&in_.dst, &in_.a, &in_.b, nil, nil}, 3
	case .Select, .F_Fn3, .I_Fn3, .U_Fn3, .Faceforward, .Refract, .Atomic_Shared, .Atomic_Buf:
		return {&in_.dst, &in_.a, &in_.b, &in_.c, nil}, 4
	case .Gather:
		ptrs = {&in_.dst, &in_.a, &in_.b, &in_.c, &in_.d}
		return ptrs, 1 + int(in_.n)
	}
	return {}, 0
}

// Reuses dead temporary and local-variable register blocks across `code`
// while keeping every `alloc_slots` block contiguous (so multi-component
// ops, swizzle sub-slices, struct field offsets and dynamic array indexing
// stay intact). Blocks touched by constants, uniforms, stage I/O or hoisted
// `init` code are pinned (`last == -2`); per-batch blocks are packed by
// linear-scan first-fit over their loop-extended live intervals.
@(private)
pack_slots :: proc(p: ^Program, blocks: []Slots) {
	if len(blocks) == 0 || p.num_slots == 0 {
		return
	}
	heap := runtime.default_allocator()
	nb := len(blocks)
	body := p.code[p.init_len:]
	work := make([]i32, p.num_slots + 3 * nb + len(body), heap)
	defer delete(work, heap)
	block_of := work[:p.num_slots]
	first := work[p.num_slots : p.num_slots + nb]
	last := work[p.num_slots + nb : p.num_slots + 2 * nb]
	next_bi := work[p.num_slots + 2 * nb : p.num_slots + 3 * nb]
	head := work[p.num_slots + 3 * nb:]

	for b, bi in blocks {
		for k in 0 ..< b.n {
			block_of[b.start + k] = i32(bi)
		}
	}
	for i in 0 ..< nb {
		first[i] = max(i32)
		last[i] = -1
	}
	for c in p.consts {
		last[block_of[c[0]]] = -2
	}
	for f in p.fills {
		last[block_of[f.slot]] = -2
	}
	for v in p.inputs {
		last[block_of[v.slot]] = -2
	}
	for v in p.outputs {
		last[block_of[v.slot]] = -2
	}
	for &in_ in p.code[:p.init_len] {
		ptrs, n := instr_reg_fields(&in_)
		for i in 0 ..< n {
			last[block_of[ptrs[i]^]] = -2
		}
	}

	for &in_, pc in body {
		ptrs, n := instr_reg_fields(&in_)
		for i in 0 ..< n {
			bi := block_of[ptrs[i]^]
			if last[bi] != -2 {
				first[bi] = min(first[bi], i32(pc))
				last[bi] = max(last[bi], i32(pc))
			}
		}
	}

	Loop_Span :: struct {
		target, end: i32,
	}
	loops := make([dynamic]Loop_Span, 0, 16, heap)
	defer delete(loops)
	for in_, pc in body {
		if (in_.op == .Jump || in_.op == .Jump_If_None) && in_.a <= i32(pc) {
			append(&loops, Loop_Span{in_.a, i32(pc)})
		}
	}
	if len(loops) > 0 {
		for bi in 0 ..< nb {
			f, l := first[bi], last[bi]
			if l < 0 {
				continue
			}
			for {
				changed := false
				for lp in loops {
					if f <= lp.end && l >= lp.target && (f < lp.target || l > lp.end) {
						if f > lp.target {
							f = lp.target
							changed = true
						}
						if l < lp.end {
							l = lp.end
							changed = true
						}
					}
				}
				if !changed {
					break
				}
			}
			first[bi], last[bi] = f, l
		}
	}

	for &h in head {
		h = -1
	}
	for bi := nb - 1; bi >= 0; bi -= 1 {
		if last[bi] >= 0 {
			f := first[bi]
			next_bi[bi] = head[f]
			head[f] = i32(bi)
		}
	}

	// Reuse `first` in-place to store each block's packed base slot once
	// its start position has been read.
	new_base := first
	next_pinned := i32(0)
	for b, bi in blocks {
		if last[bi] == -2 {
			new_base[bi] = next_pinned
			next_pinned += b.n
		}
	}

	free_after := make([dynamic]i32, 0, 256, heap)
	defer delete(free_after)
	min_end: [32]i32
	for &m in min_end {
		m = -1
	}
	for pc in 0 ..< len(body) {
		for bi := head[pc]; bi >= 0; bi = next_bi[bi] {
			w := int(blocks[bi].n)
			f, l := i32(pc), last[bi]
			placed := -1
			if w == 1 {
				n_slots := len(free_after)
				n_groups := min((n_slots + 15) >> 4, len(min_end))
				for g in 0 ..< n_groups {
					if min_end[g] >= f {
						continue
					}
					hi := min((g + 1) * 16, n_slots)
					for pos in g * 16 ..< hi {
						if free_after[pos] < f {
							placed = pos
							break
						}
					}
					if placed >= 0 {
						break
					}
				}
				if placed < 0 && n_slots > len(min_end) * 16 {
					for pos in len(min_end) * 16 ..< n_slots {
						if free_after[pos] < f {
							placed = pos
							break
						}
					}
				}
			} else {
				scan: for pos := 0; pos + w <= len(free_after); pos += 1 {
					for k in 0 ..< w {
						if free_after[pos + k] >= f {
							pos += k
							continue scan
						}
					}
					placed = pos
					break
				}
			}
			if placed < 0 {
				placed = len(free_after)
				for placed > 0 && free_after[placed - 1] < f {
					placed -= 1
				}
				for len(free_after) < placed + w {
					append(&free_after, -1)
				}
			}
			for k in 0 ..< w {
				free_after[placed + k] = l
			}
			g0, g1 := placed >> 4, min((placed + w - 1) >> 4, len(min_end) - 1)
			for g in g0 ..= g1 {
				hi := min((g + 1) * 16, len(free_after))
				me := free_after[g * 16]
				for pos in g * 16 + 1 ..< hi {
					me = min(me, free_after[pos])
				}
				if hi < (g + 1) * 16 {
					me = -1
				}
				min_end[g] = me
			}
			new_base[bi] = next_pinned + i32(placed)
		}
	}

	dyn_bis := make([dynamic]i32, 0, 8, heap)
	defer delete(dyn_bis)
	for in_ in p.code {
		bi := i32(-1)
		if in_.op == .Load_Dyn {
			bi = block_of[in_.a]
		} else if in_.op == .Store_Dyn {
			bi = block_of[in_.dst]
		}
		if bi >= 0 && (last[bi] == -2 || last[bi] >= 0) {
			seen := false
			for prev in dyn_bis {
				if prev == bi {
					seen = true
					break
				}
			}
			if !seen {
				append(&dyn_bis, bi)
			}
		}
	}
	if len(dyn_bis) > 0 {
		dyn_slots := make([]Slots, len(dyn_bis))
		for bi, i in dyn_bis {
			dyn_slots[i] = {new_base[bi], blocks[bi].n}
		}
		p.dyn_slots = dyn_slots
	}

	remap := block_of
	for b, bi in blocks {
		if last[bi] == -2 || last[bi] >= 0 {
			base := new_base[bi]
			for k in 0 ..< b.n {
				remap[b.start + k] = base + k
			}
		} else {
			for k in 0 ..< b.n {
				remap[b.start + k] = 0
			}
		}
	}
	for &c in p.consts {
		c[0] = u32(remap[c[0]])
	}
	for &f in p.fills {
		f.slot = remap[f.slot]
	}
	for &v in p.inputs {
		v.slot = remap[v.slot]
	}
	for &v in p.outputs {
		v.slot = remap[v.slot]
	}
	for &in_ in p.code {
		ptrs, n := instr_reg_fields(&in_)
		for i in 0 ..< n {
			ptrs[i]^ = remap[ptrs[i]^]
		}
	}
	p.num_slots = int(next_pinned) + len(free_after)
}

@(private)
find_oplat_channel :: proc(c: ^Checked, tex_ref, smp_ref: Oplat_Handle_Ref) -> int {
	for ch, i in c.oplat_channels {
		if ch.tex == tex_ref && ch.smp == smp_ref {
			return i
		}
	}
	assert(false, "oksl: oplat texture/sampler pair missing from Checked.oplat_channels")
	return 0
}

@(private)
lower_builtin :: proc(l: ^Lower, id: Expr_Id) -> Val {
	u := l.u
	e := u.exprs[id]
	b := e.builtin
	t := ty(u, e.type)
	if is_barrier_builtin(b) {
		if b == .Barrier {
			l.has_barrier = true
			emit(l, .Barrier)
		}
		return {-1, T_VOID}
	}
	argx := args_of(u, id)
	if is_atomic_builtin(b) {
		return lower_atomic(l, b, t, argx)
	}
	vals := make([]Val, len(argx), context.temp_allocator)
	arg_handles := make([]Oplat_Handle_Ref, len(argx), context.temp_allocator)
	for &ah in arg_handles {
		ah = ABSENT_HANDLE_REF
	}
	for a, i in argx {
		at := expr_type(u, a)
		if at.base == .Sampler {
			ch := l.sym_chan[u.exprs[a].sym]
			assert(ch >= 0 && ch < SAMPLER_COUNT, "oksl: sampler channel out of range")
			vals[i] = {ch, T_SAMPLER}
		} else if at.base == .Image {
			vals[i] = {l.sym_img[u.exprs[a].sym], at}
		} else if is_handle(at) {
			arg_handles[i] = lower_handle_ref(l, a)
			vals[i] = {0, at}
		} else {
			mark := l.next_slot
			v := lower_expr(l, a)
			for k in i + 1 ..< len(argx) {
				if may_write(u, argx[k]) {
					v = snapshot_val(l, v, mark)
					break
				}
			}
			vals[i] = v
		}
	}
	if b == .Image_Store {
		v := canonical(l, vals[2].slot, 4) if vals[2].t.base == .Float else vals[2].slot
		emit(l, .Image_Store, n = 4, k = int(vals[0].slot), a = vals[1].slot, b = v)
		return {}
	}
	at := vals[0].t
	n := cc(l, t)
	s := alloc_slots(l, n)
	if k := pow_int_exponent(u, argx) if b == .Pow else 0; k != 0 {
		// Each step its own temporary, the last the result.
		r := vals[0].slot
		for i in 1 ..< k {
			d := s if i == k - 1 else alloc_slots(l, n)
			emit(l, .F_Mul, n = n, dst = d, a = r, b = vals[0].slot)
			r = d
		}
		return {s, t}
	}
	if op := VM_BUILTINS[b][at.base]; op != .Nop {
		// Component-wise over the result, or a reduction over the first
		// argument (dot, length, any, ...) when the result is a scalar.
		count := cc(l, at) if is_scalar(t) else n
		slots: [3]i32
		for v, i in vals {
			slots[i] = widen(l, v, count) if i in BUILTINS[b].broadcast else v.slot
		}
		emit(l, op, n = count, k = int(b) if op in FN_OPS else 0, dst = s, a = slots[0], b = slots[1], c = slots[2])
		return {s, t}
	}
	#partial switch b {
	case .Mix_Bool:
		emit(l, .Select, n = n, dst = s, a = vals[1].slot, b = vals[0].slot, c = vals[2].slot)
	case .Outer_Product:
		emit(l, .Outer, n = int(vals[0].t.rows), k = int(vals[1].t.rows), dst = s, a = vals[0].slot, b = vals[1].slot)
	case .Transpose:
		emit(l, .Transpose, n = int(at.rows), k = int(at.cols), dst = s, a = vals[0].slot)
	case .Determinant:
		emit(l, .Determinant, k = int(at.cols), dst = s, a = vals[0].slot)
	case .Inverse:
		emit(l, .Inverse, k = int(at.cols), dst = s, a = vals[0].slot)
	case .Int_Bits_To_Float, .Uint_Bits_To_Float:
		return {vals[0].slot, t}
	case .Texture_Lod:
		if at.base == .Texture {
			ch := find_oplat_channel(l.checked, arg_handles[0], arg_handles[1])
			emit(l, .Texture, n = cc(l, vals[2].t), k = ch, dst = s, a = vals[2].slot, b = vals[3].slot)
		} else {
			emit(l, .Texture, n = cc(l, vals[1].t), k = int(vals[0].slot), dst = s, a = vals[1].slot, b = vals[2].slot)
		}
	case .Texel_Fetch:
		// n: 3 for a sampler2DArray's, its layer at a + 2. An int lod and
		// a uint one are the same bits: a negative int is out of range as
		// a huge uint.
		ch := find_oplat_channel(l.checked, arg_handles[0], ABSENT_HANDLE_REF) if at.base == .Texture else int(vals[0].slot)
		emit(l, .Texel_Fetch, n = cc(l, vals[1].t), k = ch, d = i32(PROFILE_RULES[u.profile].flip_y), dst = s, a = vals[1].slot, b = vals[2].slot)
	case .Texture:
		if at.base == .Texture {
			ch := find_oplat_channel(l.checked, arg_handles[0], arg_handles[1])
			emit(l, .Texture_Bias, n = cc(l, vals[2].t), k = ch, dst = s, a = vals[2].slot, b = vals[3].slot)
		} else {
			emit(l, .Texture_Bias, n = cc(l, vals[1].t), k = int(vals[0].slot), dst = s, a = vals[1].slot, b = vals[2].slot)
		}
	case .Texture_Size:
		// d: the lod is a uint (a bound channel clamps it unsigned).
		ch := find_oplat_channel(l.checked, arg_handles[0], ABSENT_HANDLE_REF) if at.base == .Texture else int(vals[0].slot)
		emit(l, .Texture_Size, n = n, k = ch, d = i32(vals[1].t.base == .Uint), dst = s, a = vals[1].slot)
	case .Image_Load:
		emit(l, .Image_Load, n = 4, k = int(vals[0].slot), dst = s, a = vals[1].slot)
	case .Image_Size:
		emit(l, .Image_Size, n = 2, k = int(vals[0].slot), dst = s)
	case .Texture_Grad:
		// The level the derivatives pick in level 0's texels, as texture()
		// picks it from the quad's: half the log2 of the longer one's
		// squared length.
		// Each step its own temporary, as everywhere: one writer each.
		ch := find_oplat_channel(l.checked, arg_handles[0], arg_handles[1]) if at.base == .Texture else int(vals[0].slot)
		uv_v := vals[2] if at.base == .Texture else vals[1]
		dx_v := vals[3] if at.base == .Texture else vals[2]
		dy_v := vals[4] if at.base == .Texture else vals[3]
		isize, size := alloc_slots(l, 2), alloc_slots(l, 2)
		emit(l, .Texture_Size, n = 2, k = ch, dst = isize, a = const_val(l, .Int, 0).slot)
		emit(l, .I_To_F, n = 2, dst = size, a = isize)
		dx, dy := alloc_slots(l, 2), alloc_slots(l, 2)
		emit(l, .F_Mul, n = 2, dst = dx, a = dx_v.slot, b = size)
		emit(l, .F_Mul, n = 2, dst = dy, a = dy_v.slot, b = size)
		lx, ly, longer, lg, lod := alloc_slots(l, 1), alloc_slots(l, 1), alloc_slots(l, 1), alloc_slots(l, 1), alloc_slots(l, 1)
		emit(l, .Dot, n = 2, dst = lx, a = dx, b = dx)
		emit(l, .Dot, n = 2, dst = ly, a = dy, b = dy)
		emit(l, .F_Fn2, k = int(Builtin.Max), dst = longer, a = lx, b = ly)
		emit(l, .F_Fn1, k = int(Builtin.Log2), dst = lg, a = longer)
		emit(l, .F_Mul, dst = lod, a = lg, b = const_val(l, .Float, 0.5).slot)
		emit(l, .Texture, n = cc(l, uv_v.t), k = ch, dst = s, a = uv_v.slot, b = lod)
	}
	return {s, t}
}

@(private)
lower_atomic :: proc(l: ^Lower, b: Builtin, t: Type, argx: []Expr_Id) -> Val {
	u := l.u
	signed := t.base == .Int
	aop: Atomic_Op
	#partial switch b {
	case .Atomic_Add:       aop = .Add
	case .Atomic_Min:       aop = .S_Min if signed else .U_Min
	case .Atomic_Max:       aop = .S_Max if signed else .U_Max
	case .Atomic_And:       aop = .And
	case .Atomic_Or:        aop = .Or
	case .Atomic_Xor:       aop = .Xor
	case .Atomic_Exchange:  aop = .Exchange
	case .Atomic_Comp_Swap: aop = .Comp_Swap
	}
	op: VM_Op
	word_slot: i32
	buf_idx: i32
	if bp, is_buf := buf_path(u, argx[0]); is_buf {
		blv := lower_buf_lvalue(l, bp)
		w := blv.idx_slot
		if blv.stride != 1 {
			prod := alloc_slots(l, 1)
			emit(l, .I_Mul, dst = prod, a = w, b = const_slot(l, u32(blv.stride)))
			w = prod
		}
		off := blv.word_off + (int(bp.swz[0]) if bp.swz_len > 0 else 0)
		if off != 0 {
			sum := alloc_slots(l, 1)
			emit(l, .I_Add, dst = sum, a = w, b = const_slot(l, u32(off)))
			w = sum
		}
		op = .Atomic_Buf
		word_slot = w
		buf_idx = i32(blv.buf_idx)
	} else {
		lv := lower_lvalue(l, argx[0])
		base_off := lv.base + (i32(lv.swz[0]) if lv.swz_len > 0 else 0)
		if lv.dyn < 0 {
			word_slot = const_slot(l, u32(base_off))
		} else if base_off == 0 {
			word_slot = lv.dyn
		} else {
			sum := alloc_slots(l, 1)
			emit(l, .I_Add, dst = sum, a = lv.dyn, b = const_slot(l, u32(base_off)))
			word_slot = sum
		}
		op = .Atomic_Shared
	}
	mark1 := l.next_slot
	v1 := lower_expr(l, argx[1])
	if len(argx) > 2 && may_write(u, argx[2]) {
		v1 = snapshot_val(l, v1, mark1)
	}
	v2 := lower_expr(l, argx[2]) if len(argx) > 2 else v1
	s := alloc_slots(l, 1)
	emit(l, op, k = int(aop), dst = s, a = word_slot, b = v1.slot, c = v2.slot, d = buf_idx)
	return {s, t}
}

// The instruction each built-in lowers to, by its first argument's base;
// the Fn ops take the Builtin in k. The rest are lowered by hand above.
@(rodata)
VM_BUILTINS := #partial [Builtin][Base]VM_Op {
	.Radians            = #partial {.Float = .F_Fn1},
	.Degrees            = #partial {.Float = .F_Fn1},
	.Sin                = #partial {.Float = .F_Fn1},
	.Cos                = #partial {.Float = .F_Fn1},
	.Tan                = #partial {.Float = .F_Fn1},
	.Asin               = #partial {.Float = .F_Fn1},
	.Acos               = #partial {.Float = .F_Fn1},
	.Atan               = #partial {.Float = .F_Fn1},
	.Sinh               = #partial {.Float = .F_Fn1},
	.Cosh               = #partial {.Float = .F_Fn1},
	.Tanh               = #partial {.Float = .F_Fn1},
	.Asinh              = #partial {.Float = .F_Fn1},
	.Acosh              = #partial {.Float = .F_Fn1},
	.Atanh              = #partial {.Float = .F_Fn1},
	.Exp                = #partial {.Float = .F_Fn1},
	.Log                = #partial {.Float = .F_Fn1},
	.Exp2               = #partial {.Float = .F_Fn1},
	.Log2               = #partial {.Float = .F_Fn1},
	.Sqrt               = #partial {.Float = .F_Fn1},
	.Inversesqrt        = #partial {.Float = .F_Fn1},
	.Floor              = #partial {.Float = .F_Fn1},
	.Ceil               = #partial {.Float = .F_Fn1},
	.Fract              = #partial {.Float = .F_Fn1},
	.Trunc              = #partial {.Float = .F_Fn1},
	.Round              = #partial {.Float = .F_Fn1},
	.Round_Even         = #partial {.Float = .F_Fn1},
	.Isnan              = #partial {.Float = .F_Fn1},
	.Isinf              = #partial {.Float = .F_Fn1},
	// The bits, every NaN as 0x7fc00000 (`canonical`).
	.Float_Bits_To_Int  = #partial {.Float = .F_Fn1},
	.Float_Bits_To_Uint = #partial {.Float = .F_Fn1},
	.Dfdx               = #partial {.Float = .Deriv_X},
	.Dfdy               = #partial {.Float = .Deriv_Y},
	.Fwidth             = #partial {.Float = .Fwidth},
	.Abs                = #partial {.Float = .F_Fn1, .Int = .I_Fn1},
	.Sign               = #partial {.Float = .F_Fn1, .Int = .I_Fn1},
	.Atan2              = #partial {.Float = .F_Fn2},
	.Pow                = #partial {.Float = .F_Fn2},
	.Mod                = #partial {.Float = .F_Fn2},
	.Step               = #partial {.Float = .F_Fn2},
	.Min                = #partial {.Float = .F_Fn2, .Int = .I_Fn2, .Uint = .U_Fn2},
	.Max                = #partial {.Float = .F_Fn2, .Int = .I_Fn2, .Uint = .U_Fn2},
	.Clamp              = #partial {.Float = .F_Fn3, .Int = .I_Fn3, .Uint = .U_Fn3},
	.Mix                = #partial {.Float = .F_Fn3},
	.Smoothstep         = #partial {.Float = .F_Fn3},
	.Length             = #partial {.Float = .Length},
	.Distance           = #partial {.Float = .Distance},
	.Dot                = #partial {.Float = .Dot},
	.Normalize          = #partial {.Float = .Normalize},
	.Cross              = #partial {.Float = .Cross},
	.Faceforward        = #partial {.Float = .Faceforward},
	.Reflect            = #partial {.Float = .Reflect},
	.Refract            = #partial {.Float = .Refract},
	.Matrix_Comp_Mult   = #partial {.Float = .F_Mul},
	.Less_Than          = #partial {.Float = .F_Lt, .Int = .I_Lt, .Uint = .U_Lt},
	.Less_Than_Equal    = #partial {.Float = .F_Le, .Int = .I_Le, .Uint = .U_Le},
	.Greater_Than       = #partial {.Float = .F_Gt, .Int = .I_Gt, .Uint = .U_Gt},
	.Greater_Than_Equal = #partial {.Float = .F_Ge, .Int = .I_Ge, .Uint = .U_Ge},
	.Equal              = #partial {.Float = .F_Eq, .Int = .I_Eq, .Uint = .I_Eq, .Bool = .I_Eq},
	.Not_Equal          = #partial {.Float = .F_Ne, .Int = .I_Ne, .Uint = .I_Ne, .Bool = .I_Ne},
	.Any                = #partial {.Bool = .Any},
	.All                = #partial {.Bool = .All},
	.Not                = #partial {.Bool = .B_Not},
}
