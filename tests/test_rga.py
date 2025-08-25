import networkx as nx

from core.rga import build_toy_graph, generate_routes


def test_generate_k_routes_simple_paths():
    G = build_toy_graph()
    # Test with A to Z (which should have multiple valid routes in the expanded network)
    routes = generate_routes("A", "Z", G, k=3, data_dir="data")
    
    assert len(routes) == 3
    for r in routes:
        # Check it's a simple path
        nodes = r["nodes"]
        assert len(nodes) == len(set(nodes))  # no duplicates
        assert nodes[0] == "A" and nodes[-1] == "Z"
        # Check edges exist in graph
        for i in range(len(nodes) - 1):
            assert G.has_edge(nodes[i], nodes[i + 1])


def test_network_size():
    G = build_toy_graph()
    # Check that we have 26 nodes (A-Z)
    assert len(G.nodes()) == 26
    # Check that we have many more edges than before
    assert len(G.edges()) > 20  # Should have around 80+ edges


def test_route_diversity():
    G = build_toy_graph()
    # Test that we can find routes between distant nodes
    routes = generate_routes("A", "Z", G, k=5, data_dir="data")
    
    # Should find multiple routes
    assert len(routes) >= 3
    
    # Routes should have different lengths
    distances = [r["base_distance"] for r in routes]
    assert len(set(distances)) > 1  # Multiple different route lengths


