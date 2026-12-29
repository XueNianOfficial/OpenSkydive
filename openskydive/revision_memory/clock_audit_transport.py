"""T1 transport-only wrapper. Preserve the sealed payload and the frozen inference code."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path


ROOT=Path("openskydive/revision_memory")
INPUT_HASH="9ee0b9275d0c0179f7cb028b05f39fb5873f44d2d09752143c495947bddd3097"
PROTOCOL_HASH="f3bafc02a478d746ed8948cc57adfa303a6e1b00fe7416b7f3e61e70053cf7cc"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def reform(raw,source):
    """Change just the top-level JSON context value to the runner's registered background."""
    if sha(raw)!=INPUT_HASH:
        raise ValueError("Wrong source packet")
    tree=ast.parse(source.decode("utf-8"))
    matches=[node.value for node in tree.body if isinstance(node,ast.Assign)
             and any(isinstance(target,ast.Name) and target.id=="CONTEXT" for target in node.targets)]
    if len(matches)!=1:raise ValueError("Expected a single frozen context")
    background=ast.literal_eval(matches[0])
    payload=json.loads(raw)
    if set(payload)!={"context","items"} or len(payload["items"])!=96:
        raise ValueError("Invalid anonymous packet")
    before=json.dumps(payload["context"],ensure_ascii=False).encode("utf-8")
    after=json.dumps(background,ensure_ascii=False).encode("utf-8")
    if raw.count(before)!=1:raise ValueError("Expected one context")
    updated=raw.replace(before,after,1)
    patched=json.loads(updated)
    if patched!={"context":background,"items":payload["items"]}:
        raise ValueError("Payload changed")
    tail=b'  "items": ['
    if tail not in raw or raw.partition(tail)[2]!=updated.partition(tail)[2]:
        raise ValueError("Changed message bytes")
    if len({x["id"] for x in patched["items"]})!=96 or any(set(x)!={"id","text"} for x in patched["items"]):
        raise ValueError("Only the 96 anonymous inputs are permitted")
    return updated,{"source":sha(raw),"adapted":sha(updated),"old_context":sha(before),
                    "runner_context":sha(after),"identical_items":sha(raw.partition(tail)[2]),"n":96}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--protocol",type=Path,required=True)
    args=p.parse_args()
    code=(ROOT/"language_run.py").read_bytes()
    if args.protocol:
        raw=args.protocol.read_bytes()
        if sha(raw)!=PROTOCOL_HASH or sha(code)!=json.loads(raw)["runtime"]["language_run.py"]:
            raise ValueError("Frozen language source mismatch")
    updated,record=reform(args.inputs.read_bytes(),code)
    record.update(source_runner=sha(code),procedure=sha(Path(__file__).read_bytes()),protocol=PROTOCOL_HASH)
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/"inputs.json").write_bytes(updated)
    report=json.dumps(record,indent=2,allow_nan=False).encode()+b"\n"
    (args.out/"transport.json").write_bytes(report)
    print("Transport",sha(report),"anonymous input",sha(updated),"items",record["n"])


if __name__=="__main__":
    main()
