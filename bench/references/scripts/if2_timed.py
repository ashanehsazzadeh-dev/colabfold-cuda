# if2_timed.py <run_intellifold.py args>: IntelliFold-2's own script, with predict_and_save timed per seed (CUDA-synchronised)
import sys, time, os, json
src_path = os.path.expanduser("~/IntelliFold/run_intellifold.py")
src = open(src_path).read()
assert src.count("\n    main(args)") == 1
src = src.replace("\n    main(args)", "\n    __h2h_patch(globals())\n    main(args)")
def __h2h_patch(g):
    import torch
    inner = g["predict_and_save"]
    def timed(*a, **k):
        torch.cuda.synchronize(); t0 = time.time(); r = inner(*a, **k); torch.cuda.synchronize()
        print(f"H2H seed {k.get('seed')} predict_and_save {(time.time() - t0) * 1000:.0f} ms", flush=True)
        return r
    g["predict_and_save"] = timed
sys.argv = [src_path] + sys.argv[1:]; sys.path.insert(0, os.path.dirname(src_path))
g = {"__name__": "__main__", "__file__": src_path, "__h2h_patch": __h2h_patch}
exec(compile(src, src_path, "exec"), g)
