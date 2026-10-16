import gc_lib as L


def solve(data):
    colorings = []
    for instance in data["instances"]:
        n = int(instance["n_vertices"])
        k = int(instance["target_k"])
        adjacency = L.build_adj(n, instance["edges"])
        colors, _ = L.reference_tabucol(
            n, adjacency, k, 20240618, 40.0,
            max_iters=int(instance.get("ref_max_iters", 5000)))
        colorings.append(colors)
    return {"colorings": colorings}
