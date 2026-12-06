// Programmatic dependent launch (FERRITE_PDL=1 launches with programmatic stream serialization). Both are no-ops otherwise.
// PDL_ENTRY: let the next kernel's blocks launch, then wait until all predecessors completed and their writes are visible.
#pragma once
#define PDL_LAUNCH asm volatile("griddepcontrol.launch_dependents;" ::: "memory")
#define PDL_WAIT asm volatile("griddepcontrol.wait;" ::: "memory")
#define PDL_ENTRY PDL_LAUNCH; PDL_WAIT;
