"""Privileged auxiliary training set rendered by the actual offline desktop."""

import base64
import io

import numpy as np
from PIL import Image

from ..desktop.env import Desktop
from . import OUT

# Pack three real panels onto a training-only canvas; no font or glyph references.
COMPOSE = """([seed,i])=>{
  init(seed,i%3===0?"transfer":"split");
  windows.mail[0]=0;windows.mail[1]=60; windows.stock[0]=540;windows.stock[1]=60;
  stack=["mail","stock"]; f.search=goods[s.product][1];
  if(i%4===0){world.intervene("reroute")}
  const lots=s.lots.filter(l=>l.sku===s.product);
  if(i%3===2){
    const lot=lots.filter(l=>!l.frozen).sort((a,b)=>b.stock-a.stock)[0];
    f.lot=lot.id;s.held[lot.id]=lot.stock
  }
  const doc=world.validDoc(); f.selected=doc.key;s.modal={kind:"read"};render();
  const veil=document.getElementById("veil");
  veil.style.cssText="background:none;backdrop-filter:none;transform:translateY(440px)";
  document.getElementById("desktop").style.cssText="transform:none;overflow:visible";
  return {order:s.order.slice(3),rev:s.rev,sku:s.product,qty:s.qty,site:s.site,seal:doc.code,
          lots:lots.map(l=>[l.stock-(s.held[l.id]||0),s.held[l.id]||0,Number(l.frozen)])};
}"""


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(105)
    with Desktop() as env:
        env.reset()
        p = env._page
        p.set_viewport_size({"width": 1440, "height": 1170})
        p.evaluate(
            "new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done)))"
        )
        cdp = p.context.new_cdp_session(p)
        labels = []
        mail, stock, docs = [], [], []
        for i, seed in enumerate(
            rng.choice(np.arange(110000, 990000), size=420, replace=False)
        ):
            label = p.evaluate(COMPOSE, [int(seed), i])
            data = cdp.send(
                "Page.captureScreenshot", {"format": "png", "optimizeForSpeed": True}
            )
            a = np.array(
                Image.open(io.BytesIO(base64.b64decode(data["data"]))).convert("RGB")
            )
            if i == 0:
                Image.fromarray(a).save(OUT / "packing.png")
            mail.append(a[60 : 60 + 665, 0:470].copy())
            stock.append(a[60 + 260 : 60 + 495, 540 + 420 : 540 + 810].copy())
            docs.append(a[440 + 450 : 440 + 565, 500:660].copy())
            labels.append(
                [
                    *map(int, label["order"]),
                    label["sku"],
                    label["rev"],
                    label["qty"],
                    *map(int, label["seal"]),
                    label["site"],
                    *np.ravel(label["lots"]),
                ]
            )
            if i % 70 == 69:
                print(i + 1, flush=True)
        np.savez(OUT / "objects.npz", mail=mail, stock=stock, docs=docs, labels=labels)


if __name__ == "__main__":
    main()
