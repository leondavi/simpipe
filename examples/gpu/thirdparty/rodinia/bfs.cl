/*
 * bfs.cl -- Rodinia BFS: level-synchronous breadth-first search on a graph
 * in adjacency-list form, two kernels per level.
 *
 * From Rodinia 3.1, opencl/bfs/Kernels.cl (kernel by Jianbin Fang, 2010).
 * Copyright (c) 2008-2011 University of Virginia. All rights reserved.
 * Redistributed under the Rodinia license terms in LICENSE (this directory).
 *
 * Changes for simpipe:
 *   - The frontier masks, the visited flags and the "over" flag are `int`
 *     instead of `char` (simpipe buffers hold 32-bit words), so the
 *     byte-addressable-store pragma is gone.
 *   The kernels are otherwise unchanged.
 *
 * BFS_1(nodes, edges, mask, updating_mask, visited, cost, no_of_nodes):
 *   nodes holds (first edge, edge count) pairs of ints; each frontier node
 *   clears its mask bit and labels its unvisited neighbours with cost + 1.
 * BFS_2(mask, updating_mask, visited, over, no_of_nodes): the labelled
 *   nodes become the next frontier; *over is set when there is one.
 * Launch: 1-D, one work-item per node, any WG size. The host runs BFS_1 and
 *   BFS_2 once per level until *over stays 0.
 */

//Structure to hold a node information
typedef struct{
	int starting;
	int no_of_edges;
} Node;
//--7 parameters
__kernel void BFS_1( const __global Node* g_graph_nodes,
					const __global int* g_graph_edges,
					__global int* g_graph_mask,
					__global int* g_updating_graph_mask,
					__global int* g_graph_visited,
					__global int* g_cost,
					const  int no_of_nodes){
	int tid = get_global_id(0);
	if( tid<no_of_nodes && g_graph_mask[tid]){
		g_graph_mask[tid]=false;
		for(int i=g_graph_nodes[tid].starting; i<(g_graph_nodes[tid].no_of_edges + g_graph_nodes[tid].starting); i++){
			int id = g_graph_edges[i];
			if(!g_graph_visited[id]){
				g_cost[id]=g_cost[tid]+1;
				g_updating_graph_mask[id]=true;
				}
			}
	}
}

//--5 parameters
__kernel void BFS_2(__global int* g_graph_mask,
					__global int* g_updating_graph_mask,
					__global int* g_graph_visited,
					__global int* g_over,
					const  int no_of_nodes
					) {
	int tid = get_global_id(0);
	if( tid<no_of_nodes && g_updating_graph_mask[tid]){

		g_graph_mask[tid]=true;
		g_graph_visited[tid]=true;
		*g_over=true;
		g_updating_graph_mask[tid]=false;
	}
}
