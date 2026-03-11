"""
# Anthropic's Original Performance Engineering Take-home

Fixed kernel with proper instruction dependencies.
"""

from collections import defaultdict
import random
import unittest

from problem import (
    Engine,
    DebugInfo,
    SLOT_LIMITS,
    VLEN,
    N_CORES,
    SCRATCH_SIZE,
    Machine,
    Tree,
    Input,
    HASH_STAGES,
    reference_kernel,
    build_mem_image,
    reference_kernel2,
)


class KernelBuilder:
    def __init__(self):
        self.instrs = []
        self.scratch = {}
        self.scratch_debug = {}
        self.scratch_ptr = 0

    def debug_info(self):
        return DebugInfo(scratch_map=self.scratch_debug)

    def alloc_scratch(self, name=None, length=1):
        addr = self.scratch_ptr
        if name is not None:
            self.scratch[name] = addr
            self.scratch_debug[addr] = (name, length)
        self.scratch_ptr += length
        assert self.scratch_ptr <= SCRATCH_SIZE
        return addr

    def alloc_vec(self, name=None):
        return self.alloc_scratch(name, VLEN)

    def emit(self, **kwargs):
        instr = {k: v for k, v in kwargs.items() if v}
        if instr:
            self.instrs.append(instr)

    def build_kernel(
        self, forest_height: int, n_nodes: int, batch_size: int, rounds: int
    ):
        n_vecs = batch_size // VLEN  # 32
        
        # Scalars
        s_n_nodes = self.alloc_scratch("n_nodes")
        s_forest_p = self.alloc_scratch("forest_p")
        s_indices_p = self.alloc_scratch("indices_p")
        s_values_p = self.alloc_scratch("values_p")
        s_tmp = [self.alloc_scratch() for _ in range(8)]
        
        # Load header
        self.emit(load=[("const", s_tmp[0], 1), ("const", s_tmp[1], 4)])
        self.emit(load=[("load", s_n_nodes, s_tmp[0]), ("load", s_forest_p, s_tmp[1])])
        self.emit(load=[("const", s_tmp[0], 5), ("const", s_tmp[1], 6)])
        self.emit(load=[("load", s_indices_p, s_tmp[0]), ("load", s_values_p, s_tmp[1])])
        
        # Vector storage
        v_idx = [self.alloc_vec(f"idx{i}") for i in range(n_vecs)]
        v_val = [self.alloc_vec(f"val{i}") for i in range(n_vecs)]
        
        # Temps
        v_node = self.alloc_vec("node")
        v_t1 = self.alloc_vec("t1")
        v_t2 = self.alloc_vec("t2")
        s_ga = [self.alloc_scratch() for _ in range(VLEN)]
        
        # Hash constants
        h_c1, h_c3 = [], []
        for _, val1, _, _, val3 in HASH_STAGES:
            c1, c3 = self.alloc_vec(), self.alloc_vec()
            s1, s3 = self.alloc_scratch(), self.alloc_scratch()
            self.emit(load=[("const", s1, val1), ("const", s3, val3)])
            self.emit(valu=[("vbroadcast", c1, s1), ("vbroadcast", c3, s3)])
            h_c1.append(c1)
            h_c3.append(c3)
        
        s_zero, s_one = self.alloc_scratch(), self.alloc_scratch()
        v_zero = self.alloc_vec("v0")
        v_one = self.alloc_vec("v1")
        v_n_nodes = self.alloc_vec("vn")
        
        self.emit(load=[("const", s_zero, 0), ("const", s_one, 1)])
        self.emit(valu=[
            ("vbroadcast", v_zero, s_zero),
            ("vbroadcast", v_one, s_one),
            ("vbroadcast", v_n_nodes, s_n_nodes),
        ])
        
        # Offsets
        s_off = []
        for i in range(n_vecs):
            off = self.alloc_scratch()
            self.emit(load=[("const", off, i * VLEN)])
            s_off.append(off)
        
        # Initial load
        for i in range(0, n_vecs, 2):
            self.emit(alu=[("+", s_tmp[0], s_indices_p, s_off[i]), ("+", s_tmp[1], s_indices_p, s_off[min(i+1, n_vecs-1)])])
            loads = [("vload", v_idx[i], s_tmp[0])]
            if i+1 < n_vecs:
                loads.append(("vload", v_idx[i+1], s_tmp[1]))
            self.emit(load=loads)
        
        for i in range(0, n_vecs, 2):
            self.emit(alu=[("+", s_tmp[0], s_values_p, s_off[i]), ("+", s_tmp[1], s_values_p, s_off[min(i+1, n_vecs-1)])])
            loads = [("vload", v_val[i], s_tmp[0])]
            if i+1 < n_vecs:
                loads.append(("vload", v_val[i+1], s_tmp[1]))
            self.emit(load=loads)
        
        self.emit(flow=[("pause",)])
        
        # Main loop - respect dependencies!
        for r in range(rounds):
            for v in range(n_vecs):
                idx = v_idx[v]
                val = v_val[v]
                
                # Addr calc (1 cycle)
                self.emit(alu=[("+", s_ga[j], s_forest_p, idx + j) for j in range(8)])
                
                # Loads (4 cycles)
                self.emit(load=[("load", v_node + 0, s_ga[0]), ("load", v_node + 1, s_ga[1])])
                self.emit(load=[("load", v_node + 2, s_ga[2]), ("load", v_node + 3, s_ga[3])])
                self.emit(load=[("load", v_node + 4, s_ga[4]), ("load", v_node + 5, s_ga[5])])
                self.emit(load=[("load", v_node + 6, s_ga[6]), ("load", v_node + 7, s_ga[7])])
                
                # XOR (can combine with first hash ops if no dependency)
                self.emit(valu=[("^", val, val, v_node)])
                
                # Hash stages - must respect dependencies within each stage
                for hi in range(6):
                    op1, _, op2, op3, _ = HASH_STAGES[hi]
                    # t1 = val op1 c1, t2 = val op3 c3 (can be parallel)
                    self.emit(valu=[(op1, v_t1, val, h_c1[hi]), (op3, v_t2, val, h_c3[hi])])
                    # val = t1 op2 t2 (depends on above)
                    self.emit(valu=[(op2, val, v_t1, v_t2)])
                
                # Index update - careful with dependencies!
                # Step 1: mask = val & 1
                self.emit(valu=[("&", v_t1, val, v_one)])
                # Step 2: offset = 1 + mask (needs mask from step 1)
                self.emit(valu=[("+", v_t2, v_one, v_t1)])
                # Step 3: idx = 2*idx (can be parallel with step 2 actually)
                self.emit(valu=[("+", idx, idx, idx)])
                # Step 4: idx = idx + offset (needs both idx*2 and offset)
                self.emit(valu=[("+", idx, idx, v_t2)])
                # Step 5: cond = idx < n_nodes (needs idx)
                self.emit(valu=[("<", v_t1, idx, v_n_nodes)])
                # Step 6: wrap (needs cond)
                self.emit(flow=[("vselect", idx, v_t1, idx, v_zero)])
        
        # Store results
        for i in range(0, n_vecs, 2):
            self.emit(alu=[("+", s_tmp[0], s_indices_p, s_off[i]), ("+", s_tmp[1], s_indices_p, s_off[min(i+1, n_vecs-1)])])
            stores = [("vstore", s_tmp[0], v_idx[i])]
            if i+1 < n_vecs:
                stores.append(("vstore", s_tmp[1], v_idx[i+1]))
            self.emit(store=stores)
        
        for i in range(0, n_vecs, 2):
            self.emit(alu=[("+", s_tmp[0], s_values_p, s_off[i]), ("+", s_tmp[1], s_values_p, s_off[min(i+1, n_vecs-1)])])
            stores = [("vstore", s_tmp[0], v_val[i])]
            if i+1 < n_vecs:
                stores.append(("vstore", s_tmp[1], v_val[i+1]))
            self.emit(store=stores)
        
        self.emit(flow=[("pause",)])


BASELINE = 147734

def do_kernel_test(
    forest_height: int,
    rounds: int,
    batch_size: int,
    seed: int = 123,
    trace: bool = False,
    prints: bool = False,
):
    print(f"{forest_height=}, {rounds=}, {batch_size=}")
    random.seed(seed)
    forest = Tree.generate(forest_height)
    inp = Input.generate(forest, batch_size, rounds)
    mem = build_mem_image(forest, inp)

    kb = KernelBuilder()
    kb.build_kernel(forest.height, len(forest.values), len(inp.indices), rounds)

    value_trace = {}
    machine = Machine(
        mem,
        kb.instrs,
        kb.debug_info(),
        n_cores=N_CORES,
        value_trace=value_trace,
        trace=trace,
    )
    machine.prints = prints
    for i, ref_mem in enumerate(reference_kernel2(mem, value_trace)):
        machine.run()
        inp_values_p = ref_mem[6]
        assert (
            machine.mem[inp_values_p : inp_values_p + len(inp.values)]
            == ref_mem[inp_values_p : inp_values_p + len(inp.values)]
        ), f"Incorrect result on round {i}"

    print("CYCLES: ", machine.cycle)
    print("Speedup over baseline: ", BASELINE / machine.cycle)
    return machine.cycle


class Tests(unittest.TestCase):
    def test_ref_kernels(self):
        random.seed(123)
        for i in range(10):
            f = Tree.generate(4)
            inp = Input.generate(f, 10, 6)
            mem = build_mem_image(f, inp)
            reference_kernel(f, inp)
            for _ in reference_kernel2(mem, {}):
                pass
            assert inp.indices == mem[mem[5] : mem[5] + len(inp.indices)]
            assert inp.values == mem[mem[6] : mem[6] + len(inp.values)]

    def test_kernel_trace(self):
        do_kernel_test(10, 16, 256, trace=True, prints=False)

    def test_kernel_cycles(self):
        do_kernel_test(10, 16, 256)


if __name__ == "__main__":
    unittest.main()
