"""Write tests/data/qe/reference.ni-soc-z-kubler.json from pw.x's data-file-schema.xml.

Usage: python reference.py <data-file-schema.xml> <pw.x output> <json out>
The eigenvalues are kept in Ry (the XML has Hartree), k in units of 2 pi/alat.
"""
import json
import re
import sys
import xml.etree.ElementTree as ET

xml, out, dest = sys.argv[1:4]
root = ET.parse(xml).getroot().find("output")
ks = root.find("band_structure").findall("ks_energies")
mag = root.find("magnetization")
text = open(out).read()
payload = {
    "source": "pw.x 7.5 (vendored build on D22-0161), serial, tests/data/qe/ni-soc-z-kubler.in, 2026-11-27",
    "converged_in": int(re.findall(r"convergence has been achieved in\s+(\d+)", text)[-1]),
    "total_energy_ry": 2.0 * float(root.find("total_energy").find("etot").text),
    "magnetization": [float(x) for x in mag.find("total_vec").text.split()],
    "absolute_magnetization": float(mag.find("absolute").text),
    "k_2pi_over_alat": [[float(x) for x in e.find("k_point").text.split()] for e in ks],
    "weights": [float(e.find("k_point").get("weight")) for e in ks],
    "eigenvalues_ry": [[2.0 * float(x) for x in e.find("eigenvalues").text.split()] for e in ks],
}
with open(dest, "w") as f:
    json.dump(payload, f, indent=1)
print(dest, len(payload["k_2pi_over_alat"]), "k,", len(payload["eigenvalues_ry"][0]), "bands",
      payload["total_energy_ry"], payload["magnetization"])
