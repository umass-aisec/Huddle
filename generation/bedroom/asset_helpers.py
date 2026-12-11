"""Read the existing LIBERO gift-box visual geometry without Isaac/MuJoCo."""
import math
import xml.etree.ElementTree as ET


def gift_box_parts(asset):
    """Import the authored base/lid boxes; omit collision and registration geoms.

    The source base has five wrapping panels followed by four ribbon strips;
    its lid has one wrapping panel and two ribbon strips. Reject changed source
    topology rather than silently interpreting another MJCF model as this asset.
    """
    parts = []
    for part_name, key, expected, wrap_count, offset in (
        ("base", "base_xml", 9, 5, [0, 0, 0]),
        ("lid", "lid_xml", 3, 1, asset["lid_offset_m"]),
    ):
        model = ET.parse(asset[key]).getroot()
        geoms = [g for g in model.findall(".//body[@name='object']/geom") if g.get("group") == "1"]
        if len(geoms) != expected:
            raise ValueError(f"Unexpected LIBERO gift-box topology in {asset[key]}")
        for index, geom in enumerate(geoms):
            if geom.get("type") != "box" or any(k in geom.attrib for k in ("quat", "euler", "axisangle")):
                raise ValueError("The LIBERO gift-box importer expects unrotated visual boxes")
            size = [float(v) * 2 for v in geom.attrib["size"].split()]
            position = [float(v) for v in geom.attrib["pos"].split()]
            if (len(size) != 3 or len(position) != 3 or not all(math.isfinite(v) for v in size + position)
                    or not all(v > 0 for v in size)):
                raise ValueError("Invalid gift-box visual geometry")
            parts.append({"name": f"{part_name}_{index}", "size_m": size,
                          "position_m": [v + shift for v, shift in zip(position, offset)],
                          "material": "wrapping" if index < wrap_count else "ribbon"})
    return parts
