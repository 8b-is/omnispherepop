/* crates/cordis-core/fasm/linker.ld */
ENTRY(_start)
SECTIONS {
    . = 1M;
    .text : { *(.text .text.*) }
    .rodata : { *(.rodata .rodata.*) }
    .data : { *(.data .data.*) }
    .bss : {
        __bss_start = .;
        *(.bss .bss.*)
        *(COMMON)
        __bss_end = .;
    }
    /DISCARD/ : { *(.eh_frame) *(.comment) }
}
