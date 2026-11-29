package oksl

import "core:fmt"
import "core:strings"

// Diagnostics are plain values: a code and its operands. Text is made only
// at the edge (`error_message`, `format_errors`) from ERROR_TEXT, where
// `{name}`, `{a}`, `{b}`, `{c}`, `{n}` and `{m}` stand for the fields,
// `{q:name}`, `{q:a}`, `{q:b}` for quoted ones and `{f:a}`, `{f:b}` for a
// token found (quoted; empty: the end of the file). Operands are names,
// types and source text, never prose: a different wording is another code.

Error_Code :: enum u8 {
	None,
	// Tokens and the preprocessor.
	Unexpected_Character,
	No_Preprocessor,
	Unknown_Directive,
	Macro_Name_Expected,
	Macro_Params,
	Macro_Arg_Count,
	Macro_Unterminated,
	Paste_Invalid,
	If_Without_If,
	Else_After_Else,
	If_Unterminated,
	If_Expression,
	If_Incomplete,
	If_Undefined,
	If_Divide,
	Line_Number,
	Error_Directive,
	// Syntax.
	Expected,
	Expected_Field,
	Expected_Variable,
	Expected_Case_Colon,
	Expected_Default_Colon,
	Expected_Ctor_Paren,
	Expected_Switch_Body,
	Expected_Name,
	Expected_Type,
	Expected_Expression,
	Expected_Body,
	Expected_While,
	Global_In_Out,
	Varying_Keyword,
	Const_Function,
	Anonymous_Struct,
	Local_Struct,
	Unknown_Type,
	// Dialect rules (DIALECT_RULES says which applies).
	Sksl_Sampler2D,
	Sksl_Child_Kind,
	Sksl_Texture_Call,
	Sksl_Discard,
	Sksl_Main_Image,
	Glsl_Shader_Type,
	Glsl_Eval,
	// Entry points.
	Entry_Signature,
	No_Entry,
	Entry_No_Body,
	No_Main_Image,
	Main_Image_Signature,
	Main_Reserved,
	No_Void_Main,
	Stage_Unsupported,
	Fragment_Only,
	Void_Main_Signature,
	// Declarations.
	Already_Declared,
	Already_Declared_At,
	Already_Defined_At,
	Input_Redeclared,
	Array_Of_Arrays,
	Array_Size_Constant,
	Array_Size_Positive,
	Struct_Redeclared,
	Struct_Sampler,
	Init_Mismatch,
	Uniform_Initializer,
	Uniform_Kind,
	Sampler_Array,
	Sampler_Not_Uniform,
	Sampler_Param,
	Too_Many_Channels,
	Header_Sampler_Array,
	Buffer_Member,
	Buffer_Writable,
	Buffer_Layout,
	Buffer_Element,
	Buffer_Use,
	Const_Needs_Init,
	Unsized_Needs_Init,
	Return_Type_Redeclared,
	// Stage variables (in, out).
	Stage_Var_Type,
	Stage_Var_Initializer,
	Flat_Required,
	Location_Required,
	Location_Taken,
	Location_Range,
	// Taps (Options.taps).
	Tap_Stage,
	Tap_Position,
	Tap_Position_Taken,
	Tap_Position_Used,
	Tap_Attribute,
	Tap_Twin,
	// Linking a vertex and a fragment shader.
	Varying_Unwritten,
	Varying_Type,
	Varying_Flat,
	Varying_Location,
	Recursion,
	Never_Defined,
	// Statements.
	Break_Outside,
	Continue_Outside,
	Must_Return,
	Returns_Void,
	Return_Mismatch,
	Condition_Type,
	Switch_Type,
	Case_Constant,
	Case_Duplicate,
	Default_Duplicate,
	Case_Outside,
	Statement_Before_Case,
	// Expressions.
	Undeclared,
	Is_Function,
	Ternary_Mismatch,
	Unary_Number,
	Not_Bool,
	Tilde_Integer,
	Inc_Number,
	Assign_Mismatch,
	Compound_Changes_Left,
	Compound_Result,
	Index_Type,
	Not_Indexable,
	Index_Range,
	Length_Type,
	No_Field,
	Binary_Undefined,
	Compare_Unsupported,
	Compare_Vectors,
	Bad_Swizzle,
	Swizzle_Mixed,
	Swizzle_Range,
	Swizzle_Repeat,
	Read_Only,
	Is_Const,
	Not_Assignable,
	// Calls and constructors.
	Unknown_Function,
	Arg_Count,
	Ambiguous_Call,
	No_Overload,
	Out_Arg_Type,
	Eval_Child,
	Eval_Args,
	Eval_Coord,
	Texture_Sampler,
	Texture_Channel,
	Not_Constructible,
	Array_Ctor_Count,
	Array_Element_Type,
	Struct_Ctor_Count,
	Struct_Field_Type,
	Ctor_No_Args,
	Ctor_Arg_Type,
	Ctor_Too_Few,
	Ctor_Matrix_Args,
	Ctor_Too_Many,
	Ctor_Components,
	// Programs (Common, Buffer A-D, Image).
	No_Image_Pass,
	Channel_No_Buffer,
	Pass_Count,
	Pass_Output,
	Pass_Not_Before,
	Pass_Missing,
	// Compute shaders and storage images.
	Vertex_Only,
	Compute_Only,
	Compute_Stage_Var,
	Compute_Implicit_Sample,
	Missing_Local_Size,
	Local_Size_Constant,
	Local_Size_Positive,
	Local_Size_Max,
	Local_Size_Conflict,
	Local_Size_Redeclared,
	Work_Group_Size_Before_Decl,
	Readonly_Writeonly,
	Write_Only,
	Image_Not_Uniform,
	Image_Format_Required,
	Image_Format_Unknown,
	Image_Format_Mismatch,
	Image_RW_Format,
	Image_Out_Param,
	Image_Param_Format,
	Param_Layout,
	Too_Many_Images,
	Opaque_Ternary,
	Opaque_Return,
	Invalid_Int_Literal,
	Case_Type,
	// Compute shared memory, barriers and atomics.
	Shared_Global,
	Shared_Initializer,
	Shared_Qualifier,
	Shared_Type,
	Shared_Size_Max,
	Atomic_Target,
	Unsupported_Atomic_Counter,
	Unsupported_Image_Atomic,
	// Options.dxbc: what Direct3D 12 lacks (gl_NumWorkGroups, a thread group
	// deeper than 64, more than 64 UAV or 128 SRV registers).
	Dxbc_Num_Work_Groups,
	Dxbc_Local_Size_Z,
	Dxbc_Too_Many_Uavs,
	Dxbc_Too_Many_Srvs,
	// Layout.Oplat push blocks.
	Oplat_Dxbc,
	Oplat_No_Push,
	Oplat_Unsupported_Resource,
	Oplat_Vertex_Input,
	Oplat_Taps,
	Push_Layout,
	Push_Profile,
	Push_Duplicate,
	Push_Mixed_Decl,
	Push_Empty,
	Push_Too_Large,
	Push_Bool,
	Push_Matrix_Shape,
	Push_Matrix_Array,
	Push_Unsupported_Field,
	Push_Block_Use,
	Push_Stage_Missing,
	Push_Stage_Name,
	Push_Stage_Count,
	Push_Stage_Field_Name,
	Push_Stage_Field_Type,
	Push_Stage_Field_Offset,
	Push_Pointer_Readonly,
	Push_Pointer_Element,
	Push_Image_Readonly,
	Oplat_Record_Type,
	Oplat_Num_Work_Groups,
	Handle_Not_Push,
	Handle_Out_Param,
	Texture_Handle,
	Sampler_Handle,
	Unsupported_Texture_Call,
}

// A diagnostic at `pos` (the user's line and column: macro expansions keep
// the position of the macro's use). The operands depend on `code`: names
// and type names, then numbers.
Error :: struct {
	pos:     Pos,
	code:    Error_Code,
	name:    string,
	a, b, c: string,
	n, m:    i64,
}

@(rodata)
ERROR_TEXT := [Error_Code]string {
	.None                  = "",
	.Unexpected_Character  = "unexpected character {q:a}",
	.No_Preprocessor       = "SkSL has no preprocessor: #{name} is not supported",
	.Unknown_Directive     = "unknown directive #{name}",
	.Macro_Name_Expected   = "#{name} needs a macro name",
	.Macro_Params          = "bad parameter list in the definition of {name}",
	.Macro_Arg_Count       = "macro {name} takes {n} arguments, got {m}",
	.Macro_Unterminated    = "unterminated argument list for macro {name}",
	.Paste_Invalid         = "pasting {q:a} and {q:b} does not give a valid token",
	.If_Without_If         = "#{name} without #if",
	.Else_After_Else       = "#{name} after #else",
	.If_Unterminated       = "#{name} without #endif",
	.If_Expression         = "invalid #{name} expression near {q:a}",
	.If_Incomplete         = "#{name} expression ends early",
	.If_Undefined          = "{q:a} is not a macro (#{name} expressions see only macros)",
	.If_Divide             = "division by zero in #{name}",
	.Line_Number           = "#line needs a line number",
	.Error_Directive       = "#error {a}",
	.Expected              = "expected '{a}', found {f:b}",
	.Expected_Field        = "expected a field name, found {f:b}",
	.Expected_Variable     = "expected a variable name, found {f:b}",
	.Expected_Case_Colon   = "expected ':' after the case value, found {f:b}",
	.Expected_Default_Colon = "expected ':' after default, found {f:b}",
	.Expected_Ctor_Paren   = "expected '(' after a type name, found {f:b}",
	.Expected_Switch_Body  = "expected '{' after switch (...), found {f:b}",
	.Expected_Name         = "expected a name after {q:a}",
	.Expected_Type         = "expected a type, found {f:a}",
	.Expected_Expression   = "expected an expression, found {f:a}",
	.Expected_Body         = "expected '{' or ';' after the parameters of {name}",
	.Expected_While        = "expected 'while' after do-block",
	.Global_In_Out         = "global '{name}' variables are not supported; the entry point takes the coordinate and returns the colour",
	.Varying_Keyword       = "{name} variables are GLSL ES 1.0; declare in and out variables",
	.Const_Function        = "a function can not be const, uniform, in or out",
	.Anonymous_Struct      = "anonymous structs are not supported",
	.Local_Struct          = "declare structs at file scope",
	.Unknown_Type          = "unknown type {q:name}",
	.Sksl_Sampler2D        = "sampler2D is not SkSL; declare `uniform shader name;` and sample it with name.eval(coord) in its pixels",
	.Sksl_Child_Kind       = "only `uniform shader` children are supported, not {name}",
	.Sksl_Texture_Call     = "{name}() is not SkSL; declare `uniform shader name;` and sample it with name.eval(coord) in its pixels",
	.Sksl_Discard          = "discard is not allowed in SkSL shaders; return half4(0) instead",
	.Sksl_Main_Image       = "mainImage is Shadertoy's entry point; compile Shadertoy code through compile_shadertoy, or define half4 main(float2 coord)",
	.Glsl_Shader_Type      = "`shader` children are SkSL; Shadertoy code samples iChannel0..3 (or a `uniform sampler2D`) with texture(channel, uv)",
	.Glsl_Eval             = ".eval is SkSL; Shadertoy code samples with texture(channel, uv), uv in 0..1",
	.Entry_Signature       = "the entry point must be half4 main(float2 coord)",
	.No_Entry              = "no entry point: define half4 main(float2 coord)",
	.Entry_No_Body         = "the entry point {name} has no body",
	.No_Main_Image         = "no entry point: define void mainImage(out vec4 fragColor, in vec2 fragCoord)",
	.Main_Image_Signature  = "mainImage must be void mainImage(out vec4 fragColor, in vec2 fragCoord)",
	.Main_Reserved         = "main is reserved in Shadertoy code; the entry point is mainImage",
	.Stage_Unsupported     = "{a} source can not be a {b} shader",
	.Fragment_Only         = "{name} is only available in fragment shaders",
	.No_Void_Main          = "no entry point: define void main()",
	.Void_Main_Signature   = "the entry point must be void main()",
	.Already_Declared      = "{name} is already declared",
	.Already_Declared_At   = "{name} is already declared at {n}:{m}",
	.Already_Defined_At    = "{name} is already defined at {n}:{m}",
	.Input_Redeclared      = "{name} is a Shadertoy input of type {a}",
	.Array_Of_Arrays       = "arrays of arrays are not supported",
	.Array_Size_Constant   = "array size must be a constant integer expression",
	.Array_Size_Positive   = "array size must be positive",
	.Struct_Redeclared     = "struct {name} is already declared",
	.Struct_Sampler        = "structs can not hold {a} values",
	.Init_Mismatch         = "can not initialize {a} {name} with {b}",
	.Uniform_Initializer   = "uniforms can not have initializers",
	.Uniform_Kind          = "uniform {name}: struct and unsized uniforms are not supported",
	.Sampler_Array         = "{a} arrays are not supported",
	.Header_Sampler_Array  = "{a} is GLSL's: this profile's channels are {b}",
	.Buffer_Member         = "buffer {name} holds one runtime-sized array (`T name[];`)",
	.Buffer_Writable       = "buffer {name} is not readonly: buffers are read-only",
	.Buffer_Layout         = "buffer {name} is {a}: buffers are laid out std430",
	.Buffer_Element        = "{a} is not a buffer element: float, int, uint, their vectors and structs of them are",
	.Buffer_Use            = "{name} is a buffer: read an element, {name}[i]",
	.Sampler_Not_Uniform   = "a {a} must be a uniform",
	.Sampler_Param         = "shaders can not be parameters; call .eval on the `uniform shader` directly",
	.Too_Many_Channels     = "at most {n} {a} uniforms are supported",
	.Const_Needs_Init      = "const {name} needs an initializer",
	.Unsized_Needs_Init    = "unsized array {name} needs an initializer",
	.Return_Type_Redeclared = "{name} is redeclared with a different return type",
	.Stage_Var_Type        = "{a} variable {name} can not be {b}; use a float, int or uint scalar or vector",
	.Stage_Var_Initializer = "{a} variable {name} can not have an initializer",
	.Flat_Required         = "integer {a} {name} needs the flat qualifier",
	.Location_Required     = "with several outputs, {name} needs layout(location = N)",
	.Location_Taken        = "{a} location {n} is already used by {name}",
	.Location_Range        = "{a} location {n} is out of range (0..{m})",
	.Tap_Stage             = "taps are for vertex shaders, not {a} shaders",
	.Tap_Position          = "a tap's position {name} must be declared `out vec4`",
	.Tap_Position_Taken    = "two taps write {name}",
	.Tap_Position_Used     = "the shader uses {name}, a tap's position",
	.Tap_Attribute         = "a tap's attribute {name} must be an `in` variable",
	.Tap_Twin              = "the tap twin {name} must be declared `in {a}`, like {b}",
	.Varying_Unwritten     = "fragment input {name} is not an output of the vertex shader",
	.Varying_Type          = "{name} is {a} in the vertex shader and {b} in the fragment shader",
	.Varying_Flat          = "{name} must be flat in both shaders or in neither",
	.Varying_Location      = "{name} is at location {n} in the fragment shader and {m} in the vertex shader",
	.Recursion             = "recursion is not supported: {a}",
	.Never_Defined         = "{name} is declared but never defined",
	.Break_Outside         = "break outside a loop or switch",
	.Continue_Outside      = "continue outside a loop",
	.Must_Return           = "{name} must return a {a}",
	.Returns_Void          = "{name} returns void",
	.Return_Mismatch       = "{name} returns {a}, not {b}",
	.Condition_Type        = "condition must be a bool, not {a}",
	.Switch_Type           = "switch needs an int or uint, not {a}",
	.Case_Constant         = "case label must be a constant integer expression",
	.Case_Duplicate        = "case {n} is already handled",
	.Default_Duplicate     = "a switch has only one default label",
	.Case_Outside          = "{name} label outside a switch",
	.Statement_Before_Case = "statements in a switch must come after a case or default label",
	.Undeclared            = "undeclared identifier {q:name}",
	.Is_Function           = "{name} is a function; call it with ()",
	.Ternary_Mismatch      = "the branches of ?: have different types ({a} and {b})",
	.Unary_Number          = "unary {name} needs a number, not {a}",
	.Not_Bool              = "! needs a bool, not {a} (use not() for vectors)",
	.Tilde_Integer         = "~ needs an integer, not {a}",
	.Inc_Number            = "++/-- needs a number, not {a}",
	.Assign_Mismatch       = "can not assign {a} to {b}",
	.Compound_Changes_Left = "{a} {name} {b} would change the type of the left side",
	.Compound_Result       = "{a} {name} {b} gives {c}, which can not be stored in {a}",
	.Index_Type            = "index must be an int, not {a}",
	.Not_Indexable         = "{a} can not be indexed",
	.Index_Range           = "index {n} is out of range for {a}",
	.Length_Type           = "length() needs an array, vector or matrix, not {a}",
	.No_Field              = "{a} has no field {q:name}",
	.Binary_Undefined      = "{a} {name} {b} is not defined",
	.Compare_Unsupported   = "comparing {a} values is not supported",
	.Compare_Vectors       = "{name} compares scalars; use lessThan() and friends for vectors",
	.Bad_Swizzle           = "bad swizzle {q:name}",
	.Swizzle_Mixed         = "bad swizzle {q:name} (mixed component sets)",
	.Swizzle_Range         = "swizzle {q:name} reads past the {n} components of {a}",
	.Swizzle_Repeat        = "swizzle {q:name} repeats a component and can not be assigned",
	.Read_Only             = "{name} is read-only",
	.Is_Const              = "{name} is const",
	.Not_Assignable        = "this expression can not be assigned to",
	.Unknown_Function      = "unknown function {q:name}",
	.Arg_Count             = "{name} takes {n} arguments, got {m}",
	.Ambiguous_Call        = "call to {name}({a}) is ambiguous",
	.No_Overload           = "no overload of {name} takes ({a})",
	.Out_Arg_Type          = "out argument must be exactly {a}",
	.Eval_Child            = "eval needs a `uniform shader` child, not {a}",
	.Eval_Args             = "{name}.eval takes one float2 coordinate",
	.Eval_Coord            = "{name}.eval takes a float2 coordinate, not {a}",
	.Texture_Sampler       = "{name} needs a sampler2D or sampler2DArray, not {a}",
	.Texture_Channel       = "{name} needs iChannel0..3 or a uniform sampler2D itself, not a parameter",
	.Not_Constructible     = "{name} can not be constructed",
	.Array_Ctor_Count      = "{a} needs {n} elements, got {m}",
	.Array_Element_Type    = "array element must be {a}, not {b}",
	.Struct_Ctor_Count     = "{a} has {n} fields, got {m} values",
	.Struct_Field_Type     = "field {name} of {a} is {b}, not {c}",
	.Ctor_No_Args          = "{a} needs arguments",
	.Ctor_Arg_Type         = "{a} can not build a {b}",
	.Ctor_Too_Few          = "{a} has too few components for {b}",
	.Ctor_Matrix_Args      = "a {a} needs a scalar, a matrix or all of its components",
	.Ctor_Too_Many         = "too many arguments for {a}",
	.Ctor_Components       = "{a} needs {n} components, got {m}",
	.No_Image_Pass         = "a program needs an Image pass",
	.Channel_No_Buffer     = "{name} reads {a}, which the program does not have",
	.Pass_Count            = "a program has 1 to {n} passes, not {m}",
	.Pass_Output           = "the output pass {n} is not one of the {m} passes",
	.Pass_Not_Before       = "{name}'s channel {n} reads pass {m}, which does not run before it (read its last frame with .Previous)",
	.Pass_Missing          = "{name}'s channel {n} reads pass {m}, which does not exist",
	.Vertex_Only           = "{name} is only available in vertex shaders",
	.Compute_Only          = "{name} is only available in compute shaders",
	.Compute_Stage_Var     = "compute shaders have no {name} stage variables; declare layout(local_size_x = N) in;",
	.Compute_Implicit_Sample = "{name} uses implicit derivatives and is not available in compute shaders; use textureLod, texelFetch or textureGrad",
	.Missing_Local_Size    = "compute shader needs layout(local_size_x = ...) in;",
	.Local_Size_Constant   = "{name} must be an integer literal",
	.Local_Size_Positive   = "{name} must be positive (got {n})",
	.Local_Size_Max        = "workgroup size {n} exceeds the maximum of {m} invocations",
	.Local_Size_Conflict   = "{name} is already declared as {n} (got {m})",
	.Local_Size_Redeclared = "workgroup size redeclared {a} {name}",
	.Work_Group_Size_Before_Decl = "gl_WorkGroupSize used before layout(local_size_*) in;",
	.Readonly_Writeonly    = "{name} can not be both readonly and writeonly",
	.Write_Only            = "{name} is write-only",
	.Image_Not_Uniform     = "an {a} must be a uniform",
	.Image_Format_Required = "storage image {name} needs a format layout qualifier (rgba8, rgba16f, rgba32f, r32f, r32ui or r32i)",
	.Image_Format_Unknown  = "unknown layout qualifier {q:name}",
	.Image_Format_Mismatch = "layout({a}) does not match {b} (expected {c})",
	.Image_RW_Format       = "storage image {name} with format {a} must be readonly or writeonly (only r32f, r32ui and r32i allow read-write)",
	.Image_Out_Param       = "storage image parameter {name} can not be {a}",
	.Image_Param_Format    = "image parameter {name} of {a} called with conflicting formats ({b} and {c})",
	.Param_Layout          = "layout qualifiers are not allowed on function parameters",
	.Too_Many_Images       = "at most {n} storage images are supported",
	.Opaque_Ternary        = "{a} values can not be selected with ?:",
	.Opaque_Return         = "{a} values can not be returned from functions",
	.Invalid_Int_Literal   = "invalid 32-bit integer literal {q:a}",
	.Case_Type             = "case label must be {a}, not {b}",
	.Shared_Global         = "shared variables must be declared at global scope",
	.Shared_Initializer    = "shared variable {name} can not have an initializer",
	.Shared_Qualifier      = "shared variable {name} can not have layout, storage, memory or interpolation qualifiers",
	.Shared_Type           = "shared variable {name} can not have type {a}",
	.Shared_Size_Max       = "shared memory size {n} bytes exceeds the maximum of {m} bytes",
	.Atomic_Target         = "{name} requires a shared variable or read-write buffer element",
	.Unsupported_Atomic_Counter = "atomic_uint counters are not supported; use atomic operations on a storage buffer or shared variable",
	.Unsupported_Image_Atomic   = "{name} is not in GLSL ES 3.10 core; use atomic operations on a storage buffer or shared variable",
	.Dxbc_Num_Work_Groups       = "gl_NumWorkGroups has no Direct3D 12 equivalent (SDL_GPU passes no group count); for DXBC, compile with Options.num_work_groups_uniform and write the count at Module.num_work_groups_offset",
	.Dxbc_Local_Size_Z          = "local_size_z = {n} is more than Direct3D 12's maximum of {m}",
	.Dxbc_Too_Many_Uavs         = "{name} needs {n} UAV registers (writable storage images and buffers); Direct3D 12 has {m}",
	.Dxbc_Too_Many_Srvs         = "{name} needs {n} SRV registers (samplers, read-only storage images and buffers); Direct3D 12 has {m}",
	.Oplat_Dxbc                 = "DXBC is not supported under the oplat layout",
	.Oplat_No_Push              = "uniforms without a push block are not yet supported under the oplat layout",
	.Oplat_Unsupported_Resource = "{a} declarations are not supported under the oplat layout",
	.Oplat_Vertex_Input         = "vertex input {name} is not supported under the oplat layout; use gl_VertexID",
	.Oplat_Taps                 = "taps are not yet supported under the oplat layout",
	.Push_Layout                = "push block {name} requires the oplat layout",
	.Push_Profile               = "push block {name} is only supported in the GLSL profile",
	.Push_Duplicate             = "push block {name}: a shader can have only one push block (already declared at {n}:{m})",
	.Push_Mixed_Decl            = "{a} declaration {name} can not be mixed with a push block",
	.Push_Empty                 = "push block {name} can not be empty",
	.Push_Too_Large             = "push block {name} is {n} bytes, over the {m}-byte limit",
	.Push_Bool                  = "push block field {name} can not contain bool ({a}); use uint instead",
	.Push_Matrix_Shape          = "push block field {name}: non-square matrix {a} is not supported",
	.Push_Matrix_Array          = "push block field {name}: array of matrices {a} is not supported",
	.Push_Unsupported_Field     = "push block field {name}: {a} fields are not yet supported",
	.Push_Block_Use             = "{name} is a push block: read a field, {name}.field",
	.Push_Stage_Missing         = "push block {name} is declared in the {a} shader but not in the {b} shader",
	.Push_Stage_Name            = "push block is named {a} in the vertex shader and {b} in the fragment shader",
	.Push_Stage_Count           = "push block {name} has {n} fields in the vertex shader and {m} in the fragment shader",
	.Push_Stage_Field_Name      = "push block field {n} is named {a} in the vertex shader and {b} in the fragment shader",
	.Push_Stage_Field_Type      = "push block field {name} is {a} in the vertex shader and {b} in the fragment shader",
	.Push_Stage_Field_Offset    = "push block field {name} is at offset {n} in the vertex shader and {m} in the fragment shader",
	.Push_Pointer_Readonly      = "push block pointer field {name} must be declared readonly",
	.Push_Pointer_Element       = "push block pointer field {name} can not point to {a}",
	.Push_Image_Readonly        = "push block storage image {name} can not be readonly; use texture2D and texelFetch instead",
	.Oplat_Record_Type          = "uniform {name} of type {a} is not yet supported under the oplat layout",
	.Oplat_Num_Work_Groups      = "num_work_groups_uniform is not supported under the oplat layout; gl_NumWorkGroups is built in",
	.Handle_Not_Push            = "{a} can only be declared in a push block or as a function parameter",
	.Handle_Out_Param           = "handle parameter {name} can not be {a}",
	.Texture_Handle             = "{name} needs a texture2D or texture2DArray, not {a}",
	.Sampler_Handle             = "{name} needs a sampler, not {a}",
	.Unsupported_Texture_Call   = "{name}() is not supported under the oplat layout",
}

// The text of a diagnostic (without its position).
error_message :: proc(e: Error, allocator := context.allocator) -> string {
	b := strings.builder_make(allocator)
	write_error_message(&b, e)
	return strings.to_string(b)
}

// "line:col: message" lines for printing ("Buffer A:line:col: message" in
// a program's sources).
format_errors :: proc(errors: []Error, allocator := context.allocator) -> string {
	b := strings.builder_make(allocator)
	for e in errors {
		if e.pos.src != .Main {
			fmt.sbprintf(&b, "%s:", SOURCE_NAMES[e.pos.src])
		}
		fmt.sbprintf(&b, "%d:%d: ", e.pos.line, e.pos.col)
		write_error_message(&b, e)
		strings.write_byte(&b, '\n')
	}
	return strings.to_string(b)
}

@(private)
write_error_message :: proc(b: ^strings.Builder, e: Error) {
	text := ERROR_TEXT[e.code]
	for i := 0; i < len(text); {
		if text[i] != '{' {
			strings.write_byte(b, text[i])
			i += 1
			continue
		}
		end := strings.index_byte(text[i:], '}')
		if end < 0 {
			strings.write_string(b, text[i:])
			return
		}
		field := text[i + 1:i + end]
		quoted := strings.has_prefix(field, "q:")
		found := strings.has_prefix(field, "f:")
		if quoted || found {
			field = field[2:]
		}
		value: string
		switch field {
		case "name":
			value = e.name
		case "a":
			value = e.a
		case "b":
			value = e.b
		case "c":
			value = e.c
		case "n":
			fmt.sbprintf(b, "%d", e.n)
			i += end + 1
			continue
		case "m":
			fmt.sbprintf(b, "%d", e.m)
			i += end + 1
			continue
		case:
			// Not a field (`'{'` in a message).
			strings.write_byte(b, '{')
			i += 1
			continue
		}
		if found && value == "" {
			strings.write_string(b, "end of file")
		} else if quoted || found {
			fmt.sbprintf(b, "%q", value)
		} else {
			strings.write_string(b, value)
		}
		i += end + 1
	}
}
