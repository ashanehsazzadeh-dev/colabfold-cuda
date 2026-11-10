"""A dump_bioemu2.py dump (LocalFold's tools/oracle: af3-any-model's own BioEmu2 port, stage by stage) as an oracle
directory the native port loads beside its input (`localfold-bioemu2 <input> --oracle=<dir>`): every stage as
`o/<stage>` in af3's model.idx/model.bin format, a scalar stage (each denoiser level's noise level) as `m o/<stage>`.

    python3 bioemu2/oracle_input.py <dump.json> <out dir>

A dump's array is {shape, dtype, b64}, little-endian float32 or int32 - written here as float32 either way, as
LocalFold's tools/bioemu2-dump.js and oracle_input.mjs did before this replaced them.
"""
import array
import base64
import json
import os
import sys


def js_number(v):
    """A number as JavaScript prints it: 160 not 160.0, 1e-7 not 1e-07."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise TypeError(v)
    if isinstance(v, int) or (v == v and abs(v) != float("inf") and v.is_integer() and abs(v) < 1e21):
        return str(int(v))
    text = repr(v)
    if "e" in text:
        mant, exp = text.split("e")
        text = f"{mant}e{'-' if exp.startswith('-') else '+'}{exp.lstrip('+-').lstrip('0') or '0'}"
    return text


def js_float_of(c):
    """Number() of one character, as Float32Array.from(<string>) takes it."""
    return float(c) if c.isdigit() else (0.0 if c.isspace() else float("nan"))


def decode(entry):
    a = array.array("i" if entry["dtype"] == "i32" else "f")
    a.frombytes(base64.b64decode(entry["b64"]))
    if sys.byteorder != "little":
        a.byteswap()
    return a


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: oracle_input.py <dump.json> <out dir>")
    dump_path, out = sys.argv[1:]
    with open(dump_path) as f:
        stages = json.load(f)["stages"]
    os.makedirs(out, exist_ok=True)
    lines, offset = [], 0
    with open(os.path.join(out, "model.bin"), "wb") as fd:
        for key, value in stages.items():
            if key.startswith(("feats.", "smiles.")) or key == "atom_keys":
                continue
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                lines.append(f"m o/{key} {js_number(value)}")
                continue
            if isinstance(value, dict) and "b64" in value:
                data = decode(value)
            elif isinstance(value, list):
                data = array.array("f", value)
            elif isinstance(value, str):   # (a string has a length too: the reference wrote its characters' Number())
                data = array.array("f", [js_float_of(c) for c in value])
            else:
                continue
            if data.typecode != "f":
                data = array.array("f", data)
            lines.append(f"t o/{key} {offset} {len(data)}")
            if sys.byteorder != "little":
                data.byteswap()
            fd.write(data.tobytes())
            offset += len(data)
    with open(os.path.join(out, "model.idx.tmp"), "w") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(os.path.join(out, "model.idx.tmp"), os.path.join(out, "model.idx"))
    print(f"{len(lines)} oracle entries -> {out}")


if __name__ == "__main__":
    main()
