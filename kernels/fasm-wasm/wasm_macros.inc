; Pure FASM 1.73 WebAssembly 1.0 Integer-Only Macro Assembler (`FP_OPS = 0`)
; Emits spec-compliant `.wasm` binaries directly via `format binary as 'wasm'`
; ZERO f32/f64 opcodes defined — floating-point instructions are impossible by construction!

WASM_I32 = 0x7F
WASM_I64 = 0x7E
WASM_VOID = 0x40
WASM_FUNC = 0x60

macro uleb128 val {
    local v, b
    v = val
    if v = 0
        db 0
    else
        while v > 0
            b = v and 0x7F
            v = v shr 7
            if v > 0
                db b or 0x80
            else
                db b
            end if
        end while
    end if
}

macro sleb128 val {
    local v, b, more
    v = val
    more = 1
    while more = 1
        b = v and 0x7F
        v = (v - b) / 128
        if (v = 0 & ((b and 0x40) = 0)) | (v = -1 & ((b and 0x40) <> 0))
            db b
            more = 0
        else
            db b or 0x80
        end if
    end while
}

macro wasm_str s {
    local len, start_pos
    uleb128 len
    start_pos = $
    db s
    len = $ - start_pos
}

; Fixed 2-byte padded ULEB128 for section/body lengths (supports sizes up to 16383 B
; while staying 100% single-pass stable in FASM forward-label resolution!)
macro uleb128_2b val {
    db ((val) and 0x7F) or 0x80
    db ((val) shr 7) and 0x7F
}

macro wasm_header {
    db 0x00, 0x61, 0x73, 0x6D ; "\0asm"
    db 0x01, 0x00, 0x00, 0x00 ; version 1
}

; Control & parametric opcodes
macro op_block_void { db 0x02, 0x40 }
macro op_loop_void  { db 0x03, 0x40 }
macro op_if_void    { db 0x04, 0x40 }
macro op_else       { db 0x05 }
macro op_end        { db 0x0B }
macro op_br d       { db 0x0C ; depth
                      uleb128 d }
macro op_br_if d    { db 0x0D
                      uleb128 d }
macro op_return     { db 0x0F }
macro op_call idx   { db 0x10
                      uleb128 idx }
macro op_drop       { db 0x1A }

; Locals
macro local_get i { db 0x20
                    uleb128 i }
macro local_set i { db 0x21
                    uleb128 i }
macro local_tee i { db 0x22
                    uleb128 i }

; Linear memory (alignment=2^align, offset)
macro i32_load align, off    { db 0x28
                               uleb128 align
                               uleb128 off }
macro i32_load8_u align, off { db 0x2D
                               uleb128 align
                               uleb128 off }
macro i32_store align, off   { db 0x36
                               uleb128 align
                               uleb128 off }

; Constants
macro i32_const v { db 0x41
                    sleb128 v }
macro i64_const v { db 0x42
                    sleb128 v }

; i32 comparisons
macro i32_eqz  { db 0x45 }
macro i32_eq   { db 0x46 }
macro i32_ne   { db 0x47 }
macro i32_lt_s { db 0x48 }
macro i32_lt_u { db 0x49 }
macro i32_gt_s { db 0x4A }
macro i32_ge_s { db 0x4E }
macro i32_ge_u { db 0x4F }

; i32 integer ALU (FP_OPS = 0)
macro i32_add   { db 0x6A }
macro i32_sub   { db 0x6B }
macro i32_mul   { db 0x6C }
macro i32_div_s { db 0x6D }
macro i32_rem_u { db 0x70 }
macro i32_and   { db 0x71 }
macro i32_or    { db 0x72 }
macro i32_xor   { db 0x73 }
macro i32_shl   { db 0x74 }
macro i32_shr_s { db 0x75 }
macro i32_shr_u { db 0x76 }

; i64 integer ALU & comparisons & conversions (for exact overflow-free p/q & isqrt)
macro i64_eqz          { db 0x50 }
macro i64_eq           { db 0x51 }
macro i64_lt_u         { db 0x54 }
macro i64_ge_u         { db 0x5A }
macro i64_add          { db 0x7C }
macro i64_sub          { db 0x7D }
macro i64_mul          { db 0x7E }
macro i64_div_s        { db 0x7F }
macro i64_div_u        { db 0x80 }
macro i64_shl          { db 0x86 }
macro i64_shr_s        { db 0x87 }
macro i64_shr_u        { db 0x88 }
macro i32_wrap_i64     { db 0xA7 }
macro i64_extend_i32_s { db 0xAC }
macro i64_extend_i32_u { db 0xAD }
