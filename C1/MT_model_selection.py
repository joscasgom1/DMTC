from sklearn.linear_model import LinearRegression
from sklearn import clone
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from scipy.sparse import csgraph
from collections import deque
import heapq
import time
import copy
from scipy.optimize import linear_sum_assignment
import random
from sklearn.model_selection import train_test_split

class NodeData:
    def __init__(self, y, X, model=None):
        """
        Stores the data and model associated with a single graph node.
        Args:
            y: Target variable array for this node.
            X: Feature matrix for this node.
            model: model instance. Defaults to None.
        """
        self.y = y
        self.X = X
        self.model = model 

    def fit(self):
        """Fits the node's model using its own X and y data."""
        if self.model is not None:
            self.model.fit(self.X, self.y)

    def predict(self, X_new):
        """
        Returns predictions for new input data using the node's model.
        Args:
            X_new: Feature matrix to predict on.
        """
        if self.model is None:
            raise ValueError("Model not set for this node")
        return self.model.predict(X_new)

class MT_model_selection:
    def __init__(self, G, variables, location_info, model=LinearRegression(), test_size=0.0, random_state = 42, loss="mse"):
        """
        Initializes the model selection environment: loads node data, fits individual models,
        and pre-computes self-loss (diagonal of the distance matrix).
        Args:
            G: NetworkX graph where nodes represent spatial units with edges defining adjacency.
            variables: Dict mapping each node to its data as {'X': array, 'y': array}.
            location_info: Dict mapping each node to its (x, y) spatial coordinates.
            model: Sklearn-compatible model to clone and fit at each node. Defaults to LinearRegression().
            test_size: Fraction of data held out as test set. If 0, all data is used for training.
            random_state: Seed for reproducibility in train/test split.
            loss: Loss function to use. Supported values: 'mse', 'deviance_poisson'.
        """
            
        self.G = G
        self.n = len(G.nodes)
        self.loss = loss
        
        self.n_idx = {node: k for k, node in enumerate(self.G.nodes())}
        self.idx_to_node = {idx: node_id for node_id, idx in self.n_idx.items()}
        self.all_nodes_ordered = list(self.G.nodes())
        self.dirty_clusters = set()


        self.GLOBAL_X = [None] * self.n
        self.GLOBAL_y = [None] * self.n
        self.TEST_X = [None] * self.n
        self.TEST_y = [None] * self.n
        self.GLOBAL_MODELS = [None] * self.n 

        for node in self.G.nodes:

            idx = self.n_idx[node]
            X_val = variables[node]["X"]
            y_val = variables[node]["y"]
            if test_size > 0:
                X_tr, X_te, y_tr, y_te = train_test_split(
                    X_val, y_val, test_size=test_size, random_state=random_state
                )
                self.GLOBAL_X[idx] = np.array(X_tr)
                self.GLOBAL_y[idx] = np.array(y_tr)
                self.TEST_X[idx] = np.array(X_te)
                self.TEST_y[idx] = np.array(y_te)

            else:
                self.GLOBAL_X[idx] = np.array(X_val) 
                self.GLOBAL_y[idx] = np.array(y_val)
                self.TEST_X[idx] = np.array(X_val) 
                self.TEST_y[idx] = np.array(y_val)

            model_instance = clone(model)
            model_instance.fit(self.GLOBAL_X[idx], self.GLOBAL_y[idx]) 
            self.GLOBAL_MODELS[idx] = model_instance
            self.G.nodes[node]["location"] = location_info[node]

        self.total_distance = np.full((self.n, self.n), np.nan, dtype=float)
        
        for idx in range(self.n):
                    X = self.GLOBAL_X[idx]
                    y = self.GLOBAL_y[idx]
                    model = self.GLOBAL_MODELS[idx]
                    self.total_distance[idx, idx] = np.sum(self.loss_function(X, y, model))
    
    def plot_graph(self, node_size=200, node_color='skyblue', edge_color='gray', with_labels=True, title="Graph"):
        """
        Plots the graph using each node's spatial location as position.
        If nodes have a 'group' attribute, colors them by group automatically.
        Args:
            node_size: Size of the nodes in the plot. Defaults to 200.
            node_color: Color(s) for the nodes. Overridden if 'group' attribute exists. Defaults to 'skyblue'.
            edge_color: Color of the edges. Defaults to 'gray'.
            with_labels: Whether to display node IDs. Defaults to True.
            title: Title of the plot. Defaults to 'Graph'.
        """
        
        pos = {node: self.G.nodes[node]['location'] for node in self.G.nodes}
        groups = nx.get_node_attributes(self.G, 'group')

        if groups:
            unique_groups = sorted(list(set(groups.values())))
            colormap = plt.cm.get_cmap('tab10', len(unique_groups))

            group_color_map = {g_id: colormap(i) for i, g_id in enumerate(unique_groups)}
            
            node_color = [group_color_map[groups[n]] for n in self.G.nodes]

        plt.figure(figsize=(8, 8))
        nx.draw(
            self.G,
            pos=pos,
            node_color=node_color, 
            edge_color=edge_color,
            with_labels=with_labels,
            node_size=node_size
        )
        plt.title(title)
        plt.show()

    def fit_all(self): 
        """Refits every node's model using its training data stored in GLOBAL_X and GLOBAL_y."""
        for idx in range(self.n):
            X = self.GLOBAL_X[idx]
            y = self.GLOBAL_y[idx]
            model = self.GLOBAL_MODELS[idx]
            model.fit(X, y)

    def loss_function(self, X, y, model):
        """
        Computes the element-wise loss between true and predicted values.
        Args:
            X: Feature matrix.
            y: True target values.
            model: Fitted model used for prediction.
        Returns:
            Array of per-sample losses (MSE or Poisson deviance depending on self.loss).
        """
        y_pred = model.predict(X) 
        if self.loss=="mse":
            return (y - y_pred) ** 2 
        elif self.loss =="deviance_poisson":
            y_pred = np.maximum(y_pred, 1e-6)
            y_safe = np.maximum(y, 1e-6)
            return 2 * (y_safe * np.log(y_safe / y_pred) - (y_safe - y_pred))

    def distances(self):
        """
        Computes the cross-loss distance matrix d[i, j] = loss when node i's data
        is predicted by node j's model. Only computed for directly connected node pairs (edges).
        Result is stored in self.distances.
        """
        d_m = np.full((self.n, self.n), np.nan, dtype=float)
        
        for u, v in self.G.edges():
            idx_u = self.n_idx[u]
            idx_v = self.n_idx[v]
            
            X_u = self.GLOBAL_X[idx_u]
            y_u = self.GLOBAL_y[idx_u]
            model_u = self.GLOBAL_MODELS[idx_u]

            X_v = self.GLOBAL_X[idx_v]
            y_v = self.GLOBAL_y[idx_v]
            model_v = self.GLOBAL_MODELS[idx_v]
            
            d_m[idx_u, idx_v] = np.sum(self.loss_function(X_u, y_u, model_v))
            d_m[idx_v, idx_u] = np.sum(self.loss_function(X_v, y_v, model_u))

        self.distances = d_m

    def sol_definition_from_dict(self, assignment_dict):
        """
        Converts a raw assignment dict (median -> list of nodes) into the standard
        solution format used throughout VNS, computing the optimal center and cost for each cluster.
        Args:
            assignment_dict: Dict {center_node: [list of nodes]}.
        Returns:
            Dict {cluster_id: {'nodes': set, 'model': node_id, 'cost': float}}.
        """
        p = len(assignment_dict)
        solution = {
            i: {
                "nodes": set(nodes), 
                "model": None,       
                "cost": 0.0          
            }
            for i, (center, nodes) in enumerate(assignment_dict.items())
        }
        
        for i in range(p):
            solution[i]["model"], solution[i]["cost"] = self.update_cluster_center(solution[i]["nodes"], cluster_id=i)

        return solution
    
    def _ensure_distances(self, row_indices, col_indices):
        """
        Lazily fills missing entries in self.total_distance for the given row/column index pairs.
        Uses vectorized batch inference to compute cross-losses efficiently.
        Args:
            row_indices: List of node indices (rows) to evaluate.
            col_indices: List of model indices (columns) to evaluate against.
        """
        row_indices_arr = np.array(row_indices)
        unique_cols = np.unique(col_indices)

        for c_idx in unique_cols:
            current_vals = self.total_distance[row_indices_arr, c_idx]
            mask_needed = np.isnan(current_vals)
            
            if not np.any(mask_needed): continue
            
            rows_to_calc = row_indices_arr[mask_needed]
            model_candidate = self.GLOBAL_MODELS[c_idx]
            
            X_batch_list = [self.GLOBAL_X[r] for r in rows_to_calc]
            y_batch_list = [self.GLOBAL_y[r] for r in rows_to_calc]
            
            X_batch = np.vstack(X_batch_list)
            y_batch = np.concatenate([y.ravel() for y in y_batch_list])
            
            all_errors = self.loss_function(X_batch, y_batch, model_candidate)
            cursor = 0
            for i, r_idx in enumerate(rows_to_calc):
                count = len(y_batch_list[i]) 
                scalar_error = np.sum(all_errors[cursor : cursor + count])
                self.total_distance[r_idx, c_idx] = scalar_error
                cursor += count

    def update_cluster_center(self, nodes_set, cluster_id=None):
        """
        Finds the optimal representative (center) for a set of nodes by minimizing
        the total within-cluster loss. Fills any missing distance entries as needed.
        Args:
            nodes_set: Set of node IDs forming the cluster.
            cluster_id: Optional cluster ID used to mark the cluster as dirty.
        Returns:
            Tuple (best_node_id, min_cost).
        """
        nodes_list = list(nodes_set)
        if not nodes_list: return None, 0.0
            
        cluster_indices = [self.n_idx[n] for n in nodes_list]

        self._ensure_distances(cluster_indices, cluster_indices)
        
        sub_matrix = self.total_distance[np.ix_(cluster_indices, cluster_indices)]
        costs = np.sum(sub_matrix, axis=0)
        
        min_idx_local = np.argmin(costs)
        min_cost = costs[min_idx_local]
        
        best_candidate_idx = cluster_indices[min_idx_local]
        best_model_node_id = self.idx_to_node[best_candidate_idx]
        
        if cluster_id is not None:
            self.dirty_clusters.add(cluster_id)
        
        return best_model_node_id, min_cost

    def _get_fuzzy_candidate(self, solution, n_top=3):
        """
        Returns a randomly selected cluster from the top-n worst clusters by cost.
        This non-deterministic selection helps avoid cycling in the VNS.
        Args:
            solution: Current solution dict.
            n_top: Number of worst clusters to sample from. Defaults to 3.
        Returns:
            Cluster ID of the selected candidate.
        """
        sorted_cids = sorted(solution, key=lambda k: solution[k]['cost'], reverse=True)
        candidates = sorted_cids[:min(n_top, len(sorted_cids))]
        return random.choice(candidates)

    def VNS(self, initial_solution, max_seconds=30, report_test = False, random_state = 42, max_no_improve=None, track_convergence=False):
        """
        Runs the Variable Neighborhood Search (VNS) metaheuristic to optimize the clustering.
        Alternates between shaking (diversification) and deep local search (intensification).
        Args:
            initial_solution: Starting solution dict in the standard format.
            max_seconds: Time budget in seconds. Defaults to 30.
            report_test: If True, prints test cost of the best solution at the end.
            random_state: Seed for reproducibility. Defaults to 42.
        Returns:
            Best solution dict found within the time limit.
        """
        random.seed(random_state)
        np.random.seed(random_state)
        
        start_time = time.time()
        current_solution = copy.deepcopy(initial_solution)
        self.dirty_clusters = set(current_solution.keys())
        
        for cid in current_solution:
             self.update_cluster_center(current_solution[cid]['nodes'], cluster_id=cid)

        self.search_smart_initial_solution(current_solution, max_iterations=0)
        
        best_global_solution = copy.deepcopy(current_solution)
        best_global_cost = sum(d['cost'] for d in current_solution.values())
        convergence_log = [(0.0, best_global_cost)]
        shaking_neighborhoods = [
            "teleport_centers",            
            "mys_split_merge_predictive",
            "mst_branch_pruning",
            "random_spanning_tree",
        ]
        
        it = 0
        no_improve_iters = 0

        while (time.time() - start_time) < max_seconds:
            if max_no_improve is not None and no_improve_iters >= max_no_improve:
                break
            k = 0
            while k < len(shaking_neighborhoods):
                if (time.time() - start_time) > max_seconds: break
                
                env = shaking_neighborhoods[k]
                
                backup_solution = copy.deepcopy(current_solution)
                backup_cost = sum(d['cost'] for d in current_solution.values())

                shaking_happened = False
                if env == "teleport_centers":
                    shaking_happened = self.neighborhood_teleport_centers(current_solution, check_improvement=False)
                elif env == "mys_split_merge_predictive":
                    shaking_happened = self.neighborhood_split_predictive_merge(current_solution, check_improvement=False)
                elif env == "random_spanning_tree":
                    shaking_happened = self.neighborhood_random_spanning_tree(current_solution)
                elif env == "mst_branch_pruning":
                    shaking_happened = self.neighborhood_mst_branch_pruning(current_solution)
                if not shaking_happened:
                    k += 1
                    continue

                best_global_cost_ref = [best_global_cost]
                self.deep_local_search(current_solution, start_time, max_seconds,
                       convergence_log=convergence_log,
                       best_global_cost_ref=best_global_cost_ref)
                best_global_cost = best_global_cost_ref[0]
                
                new_cost = sum(d['cost'] for d in current_solution.values())
                
                if new_cost < backup_cost - 1e-4:
                    if new_cost < best_global_cost:
                        best_global_cost = new_cost
                    best_global_solution = copy.deepcopy(current_solution)
                    no_improve_iters = 0
                    k = 0
                else:
                    current_solution = backup_solution
                    k += 1
            
            it += 1
            no_improve_iters += 1
        total_time = time.time() - start_time    
        if report_test:   
            final_test_cost = self.get_global_test_cost(best_global_solution)
            
            print("-" * 60)
            print(f"TEST COMPARATIVE:")
            print(f"    Final   (Test): {final_test_cost:.4f}")
            print("-" * 60)  
        if track_convergence:
            return best_global_solution, convergence_log
        return best_global_solution

    def neighborhood_mst_branch_pruning(self, solution):
        """
        Shaking operator (k=4): identifies leaf nodes on the MST of each cluster and
        attempts to prune contiguous chains of degree-2 nodes into adjacent clusters.
        Uses a random center selection to avoid getting stuck in symmetric structures.
        Args:
            solution: Current solution dict, modified in place.
        Returns:
            True if a move was applied, False otherwise.
        """
        n_candidates = 50
        max_depth = 60

        node_to_cid = {node: cid for cid, data in solution.items() for node in data['nodes']}

        all_boundary_nodes = []
        for u, v in self.G.edges():
            cid_u = node_to_cid.get(u)
            cid_v = node_to_cid.get(v)
            if cid_u is not None and cid_v is not None and cid_u != cid_v:
                all_boundary_nodes.append((u, cid_u, cid_v))
                all_boundary_nodes.append((v, cid_v, cid_u))

        if not all_boundary_nodes: return False

        candidates = list(set(all_boundary_nodes))
        random.shuffle(candidates)
        candidates = candidates[:n_candidates]

        for boundary_node, cid_origin, cid_dest in candidates:
            nodes_origin = solution[cid_origin]['nodes']
            if len(nodes_origin) < 2: continue

            subg_origin = self.G.subgraph(nodes_origin)
            if not nx.is_connected(subg_origin): continue
            mst = nx.minimum_spanning_tree(subg_origin)

            if mst.degree[boundary_node] != 1:
                continue

            all_potential_centers = list(mst.nodes())
            if len(all_potential_centers) > 1:
                all_potential_centers.remove(boundary_node)

            center_node = random.choice(all_potential_centers)
            if boundary_node == center_node: continue

            try:
                path = nx.shortest_path(mst, source=boundary_node, target=center_node)
            except: continue

            safe_nodes_to_move = [boundary_node]
            for i in range(1, min(len(path) - 1, max_depth)):
                current = path[i]
                if mst.degree[current] == 2:
                    safe_nodes_to_move.append(current)
                else:
                    break

            cost_origin_curr = solution[cid_origin]['cost']
            cost_dest_curr   = solution[cid_dest]['cost']
            base_total = cost_origin_curr + cost_dest_curr

            best_move = None
            best_gain = 0.0

            current_accum = set()
            for node in safe_nodes_to_move:
                current_accum.add(node)

                remaining_origin = nodes_origin - current_accum
                new_dest_nodes   = solution[cid_dest]['nodes'] | current_accum

                center_src_new, cost_src_new = self.update_cluster_center(remaining_origin, cid_origin)
                center_tgt_new, cost_tgt_new = self.update_cluster_center(new_dest_nodes,   cid_dest)

                gain = base_total - (cost_src_new + cost_tgt_new)

                if gain > best_gain:
                    best_gain = gain
                    best_move = {
                        'move_nodes': current_accum.copy(),
                        'rem_origin': remaining_origin,
                        'new_dest':   new_dest_nodes,
                        'c_src': center_src_new, 'cost_src': cost_src_new,
                        'c_tgt': center_tgt_new, 'cost_tgt': cost_tgt_new,
                        'cid_src': cid_origin,   'cid_tgt':  cid_dest
                    }

            if best_move and best_gain > 1e-5:
                m = best_move
                solution[m['cid_src']]['nodes'] = m['rem_origin']
                solution[m['cid_src']]['model'] = m['c_src']
                solution[m['cid_src']]['cost']  = m['cost_src']

                solution[m['cid_tgt']]['nodes'] = m['new_dest']
                solution[m['cid_tgt']]['model'] = m['c_tgt']
                solution[m['cid_tgt']]['cost']  = m['cost_tgt']

                for n in m['move_nodes']:
                    node_to_cid[n] = m['cid_tgt']

                self.dirty_clusters.add(m['cid_src'])
                self.dirty_clusters.add(m['cid_tgt'])

                return True

        return False

    def deep_local_search(self, solution, start_time=None, max_seconds=None,convergence_log=None, best_global_cost_ref=None):
        """
        Iterative local search that repeatedly applies neighborhood operators until no improvement is found.
        Combines outlier grafting, split-and-merge, and boundary refinement.
        Args:
            solution: Current solution dict, modified in place.
            start_time: Reference time for the global time budget check.
            max_seconds: Maximum allowed elapsed time in seconds.
        Returns:
            True if any improvement was made, False otherwise.
        """
        total_improvement = False
        
        while True:
            if start_time and max_seconds:
                if (time.time() - start_time) > max_seconds: break
            
            iteration_improved = False
            
            if self.neighborhood_split_branch_and_graft_global_outliers_first_improvement(solution):
                iteration_improved = True
                total_improvement = True
                if convergence_log is not None and best_global_cost_ref is not None:
                    current_cost = sum(d['cost'] for d in solution.values())
                    if current_cost < best_global_cost_ref[0]:
                        best_global_cost_ref[0] = current_cost
                        convergence_log.append((time.time() - start_time, current_cost))
            
            if self.neighborhood_split_predictive_merge(solution, check_improvement=True):
                iteration_improved = True
                total_improvement = True
                if convergence_log is not None and best_global_cost_ref is not None:
                    current_cost = sum(d['cost'] for d in solution.values())
                    if current_cost < best_global_cost_ref[0]:
                        best_global_cost_ref[0] = current_cost
                        convergence_log.append((time.time() - start_time, current_cost))

            cost_before = sum(d['cost'] for d in solution.values())
            self.refine_boundaries_incremental(solution)
            cost_after = sum(d['cost'] for d in solution.values())
            
            if cost_after < cost_before - 1e-5:
                iteration_improved = True
                total_improvement = True
                if convergence_log is not None and best_global_cost_ref is not None:
                    current_cost = sum(d['cost'] for d in solution.values())
                    if current_cost < best_global_cost_ref[0]:
                        best_global_cost_ref[0] = current_cost
                        convergence_log.append((time.time() - start_time, current_cost))
            
            if not iteration_improved:
                break
        
        return total_improvement

    def search_smart_initial_solution(self, solution, max_iterations=10):
        """
        Warm-start constructive phase: iteratively applies Split & Merge in greedy mode
        to stabilize the topology before entering the main VNS loop.
        Args:
            solution: Initial solution dict, modified in place.
            max_iterations: Maximum number of improvement iterations. Defaults to 10.
        Returns:
            The improved solution dict.
        """
        for i in range(max_iterations):
            improved = self.neighborhood_split_predictive_merge(solution, check_improvement=True)
            
            if improved:
                current_cost = sum(d['cost'] for d in solution.values())
            else:
                break
        
        return solution

    def neighborhood_teleport_centers(self, solution, check_improvement=True):
        """
        Structural neighborhood operator: merges the two most similar adjacent clusters
        (excluding the worst one) and splits the worst cluster into two using its polar nodes.
        Reassigns all nodes via graph Voronoi.
        Args:
            solution: Current solution dict, modified in place.
            check_improvement: If True, only applies the move if it improves total cost (with 1% margin).
        Returns:
            True if the solution was modified, False otherwise.
        """
        cluster_ids = list(solution.keys())
        current_centers = [solution[cid]['model'] for cid in cluster_ids]
        
        if len(current_centers) < 3: return False

        worst_cid = self._get_fuzzy_candidate(solution, n_top=3)
        worst_cluster_data = solution[worst_cid]
        
        node_to_cid = {}
        for cid, data in solution.items():
            for node in data['nodes']:
                node_to_cid[node] = cid
        
        adjacent_pairs = set()
        for u, v in self.G.edges():
            if u in node_to_cid and v in node_to_cid:
                cid_u, cid_v = node_to_cid[u], node_to_cid[v]
                if cid_u != cid_v:
                    pair = tuple(sorted((cid_u, cid_v)))
                    adjacent_pairs.add(pair)
        
        best_pair = None
        min_similarity_cost = float('inf')
        
        for cid1, cid2 in adjacent_pairs:
            id1, id2 = int(cid1), int(cid2)
            bad_id = int(worst_cid)
            if id1 == bad_id or id2 == bad_id:
                continue
                
            c1_node = solution[cid1]['model']
            c2_node = solution[cid2]['model']
            
            idx_c1 = self.n_idx[c1_node]
            idx_c2 = self.n_idx[c2_node]
            
            X_c1, y_c1 = self.GLOBAL_X[idx_c1], self.GLOBAL_y[idx_c1]
            X_c2, y_c2 = self.GLOBAL_X[idx_c2], self.GLOBAL_y[idx_c2]
            
            model_c1 = self.GLOBAL_MODELS[idx_c1]
            model_c2 = self.GLOBAL_MODELS[idx_c2]
            
            d1 = np.sum(self.loss_function(X_c2, y_c2, model_c1))
            d2 = np.sum(self.loss_function(X_c1, y_c1, model_c2))
            similarity = d1 + d2
            
            if similarity < min_similarity_cost:
                min_similarity_cost = similarity
                best_pair = (c1_node, c2_node)

        if not best_pair: return False

        center_to_remove = best_pair[1]
        
        centers_temp = [c for c in current_centers if c != center_to_remove]
        
        nodes_in_worst = list(worst_cluster_data['nodes'])
        old_center_worst = worst_cluster_data['model']
        
        if len(nodes_in_worst) < 2: return False
            
        indices = [self.n_idx[n] for n in nodes_in_worst]
        
        self._ensure_distances(indices, indices) 
        
        sub_matrix = self.total_distance[np.ix_(indices, indices)]
        sub_matrix = np.nan_to_num(sub_matrix, nan=-1.0) 
        
        flat_idx = np.argmax(sub_matrix)
        r_local, c_local = np.unravel_index(flat_idx, sub_matrix.shape)
        
        pole_a = nodes_in_worst[r_local]
        pole_b = nodes_in_worst[c_local]
        
        if pole_a == pole_b:
            pole_a = nodes_in_worst[0]
            pole_b = nodes_in_worst[-1]
            
        final_centers = [c for c in centers_temp if c != old_center_worst]
        final_centers.append(pole_a)
        final_centers.append(pole_b)
        
        if len(final_centers) != len(current_centers): return False

        new_assignment = self._assign_voronoi_on_graph(final_centers)
        
        new_solution = {}
        total_new_cost = 0.0
        
        for i, center in enumerate(final_centers):
            nodes = new_assignment.get(i, set())
            if not nodes: return False
            
            best_model_node, cost = self.update_cluster_center(nodes,cluster_id=i)
            
            new_solution[i] = {
                'nodes': nodes,
                'model': best_model_node,
                'cost': cost
            }
            total_new_cost += cost
            
        if check_improvement:
                    if total_new_cost < sum(d['cost'] for d in solution.values()) * 1.01: 
                        solution.clear(); solution.update(new_solution)
                        self.dirty_clusters.update(new_solution.keys())
                        return True
                    return False

        else:
            solution.clear(); solution.update(new_solution)
            self.dirty_clusters.update(new_solution.keys())
            return True
    
    def neighborhood_split_branch_and_graft_global_outliers_first_improvement(self, solution):
        """
        First-improvement outlier grafting: identifies the globally worst-fitting nodes,
        attempts to cut them from their cluster and graft them into a neighboring cluster.
        Applies the first valid move found and returns immediately.
        Uses a tabu list to avoid repeating recent moves.
        Args:
            solution: Current solution dict, modified in place.
        Returns:
            True if a move was applied, False otherwise.
        """
        import networkx as nx
        import numpy as np
        from collections import deque
        
        verbose = False 
        n_global_outliers = 20
        tabu_size = 20 

        if not hasattr(self, 'tabu_moves'):
            self.tabu_moves = deque(maxlen=tabu_size)

        all_errors = []
        node_to_cid = {}
        
        for cid, data in solution.items():
            center = data['model']
            idx_center = self.n_idx[center]
            nodes = list(data['nodes'])
            for n in nodes: node_to_cid[n] = cid
            
            if not nodes: continue
            
            idx_nodes = [self.n_idx[n] for n in nodes]
            self._ensure_distances(idx_nodes, [idx_center])
            errors = self.total_distance[idx_nodes, idx_center]
            
            for i, err in enumerate(errors):
                if err > 1e-4: 
                    n = nodes[i]
                    if n != center:
                        all_errors.append((err, n, cid))

        if not all_errors: return False

        all_errors.sort(key=lambda x: x[0], reverse=True)
        candidates = all_errors[:n_global_outliers]
        
        subgraphs_cache = {} 

        for outlier_err, outlier_node, source_cid in candidates:
            
            center = solution[source_cid]['model']
            nodes_in_cluster = list(solution[source_cid]['nodes'])
            
            if len(nodes_in_cluster) < 2: continue

            if source_cid not in subgraphs_cache:
                subgraphs_cache[source_cid] = self.G.subgraph(nodes_in_cluster)
            subgraph = subgraphs_cache[source_cid]

            try:
                tree = nx.bfs_tree(subgraph, source=center)
                path = nx.shortest_path(tree, source=center, target=outlier_node)
            except: continue
            
            if len(path) < 2: continue

            cut_node_v = None
            idx_outlier = self.n_idx[outlier_node]
            idx_center_global = self.n_idx[center]
            path_indices = [self.n_idx[n] for n in path]
            self._ensure_distances(path_indices, [idx_outlier])

            for k in range(1, len(path)):
                node = path[k]
                idx_n = self.n_idx[node]
                c_center = self.total_distance[idx_n, idx_center_global]
                c_outlier = self.total_distance[idx_n, idx_outlier]
                if c_outlier < c_center:
                    cut_node_v = node
                    break
            
            if cut_node_v is None: cut_node_v = outlier_node

            branch_nodes = nx.descendants(tree, cut_node_v)
            branch_nodes.add(cut_node_v)
            core_nodes = set(nodes_in_cluster) - branch_nodes

            if not core_nodes or not branch_nodes: continue

            c_core_new, cost_core_new = self.update_cluster_center(core_nodes)

            neighbor_clusters = set()
            for node in branch_nodes:
                for nbr in self.G.neighbors(node):
                    nbr_cid = node_to_cid.get(nbr)
                    if nbr_cid is not None and nbr_cid != source_cid:
                        neighbor_clusters.add(nbr_cid)
            
            if not neighbor_clusters: continue

            lista_vecinos = list(neighbor_clusters)
            import random
            random.shuffle(lista_vecinos)

            for nbr_cid in lista_vecinos:
                
                move_signature = (source_cid, nbr_cid, outlier_node)
                if move_signature in self.tabu_moves: 
                    continue

                combined_nodes = solution[nbr_cid]['nodes'] | branch_nodes
                c_nbr_sim, cost_nbr_sim = self.update_cluster_center(combined_nodes)
                
                total_scenario_cost = cost_core_new + cost_nbr_sim
                cost_old_pair = solution[source_cid]['cost'] + solution[nbr_cid]['cost']
                
                if total_scenario_cost < cost_old_pair * 1.05:
                    
                    if verbose:
                        diff = total_scenario_cost - cost_old_pair
                        print(f"    [First Improv] Fast graft {outlier_node} from C{source_cid} -> C{nbr_cid}. Diff: {diff:.2f}")

                    self.tabu_moves.append(move_signature)
                    
                    solution[source_cid]['nodes'] = core_nodes
                    solution[source_cid]['model'] = c_core_new
                    solution[source_cid]['cost'] = cost_core_new
                    
                    solution[nbr_cid]['nodes'] = combined_nodes
                    solution[nbr_cid]['model'] = c_nbr_sim
                    solution[nbr_cid]['cost'] = cost_nbr_sim
                    
                    self.dirty_clusters.add(source_cid)
                    self.dirty_clusters.add(nbr_cid)
                    
                    return True 
        return False

    def neighborhood_split_predictive_merge(self, solution, check_improvement=True):
        """
        Split & Merge operator: splits the worst cluster into two parts using polar nodes
        and multi-source BFS, then merges the most similar pair of adjacent clusters.
        Args:
            solution: Current solution dict, modified in place.
            check_improvement: If True (greedy mode), only applies if cost decreases.
                            If False (shaking mode), always applies.
        Returns:
            True if the solution was modified, False otherwise.
        """
        import numpy as np
        import networkx as nx
        from collections import deque
        import random
        
        current_max_id = max(solution.keys()) if solution else 0
        next_new_id = current_max_id + 1

        worst_cid = self._get_fuzzy_candidate(solution, n_top=3)
        worst_data = solution[worst_cid]
        nodes_worst = list(worst_data['nodes'])
        
        if len(nodes_worst) < 2: return False

        indices = [self.n_idx[n] for n in nodes_worst]
        
        self._ensure_distances(indices, indices)
        
        sub_matrix = self.total_distance[np.ix_(indices, indices)]
        sub_matrix_clean = np.nan_to_num(sub_matrix, nan=-1.0)
        np.fill_diagonal(sub_matrix_clean, -1.0)
        
        flat_idx = np.argmax(sub_matrix_clean)
        r_local, c_local = np.unravel_index(flat_idx, sub_matrix_clean.shape)
        pole_a = nodes_worst[r_local]
        pole_b = nodes_worst[c_local]
        
        if pole_a == pole_b: 
            pole_a, pole_b = nodes_worst[0], nodes_worst[-1]

        nodes_worst_set = set(nodes_worst)
        q = deque()
        q.append((pole_a, 'A'))
        q.append((pole_b, 'B'))
        assignments = {pole_a: 'A', pole_b: 'B'}
        
        while q:
            curr, label = q.popleft()
            for nbr in self.G.neighbors(curr):
                if nbr in nodes_worst_set and nbr not in assignments:
                    assignments[nbr] = label
                    q.append((nbr, label))
        
        set_a = {n for n, l in assignments.items() if l == 'A'}
        set_b = {n for n, l in assignments.items() if l == 'B'}
        
        unreached = nodes_worst_set - (set_a | set_b)
        if unreached: set_a.update(unreached)
        if not set_a or not set_b: return False

        center_a, cost_a = self.update_cluster_center(set_a)
        center_b, cost_b = self.update_cluster_center(set_b)
        
        temp_solution = solution.copy()
        temp_solution[worst_cid] = {'nodes': set_a, 'model': center_a, 'cost': cost_a}
        
        id_child_b = next_new_id
        temp_solution[id_child_b] = {'nodes': set_b, 'model': center_b, 'cost': cost_b}
        next_new_id += 1

        node_to_cid = {}
        for cid, data in temp_solution.items():
            for node in data['nodes']:
                node_to_cid[node] = cid
                
        adjacent_pairs = set()
        for u, v in self.G.edges():
            if u in node_to_cid and v in node_to_cid:
                cid_u, cid_v = node_to_cid[u], node_to_cid[v]
                if cid_u != cid_v:
                    pair = tuple(sorted((cid_u, cid_v)))
                    if pair == tuple(sorted((worst_cid, id_child_b))):
                        continue
                    adjacent_pairs.add(pair)
        
        pairs_list = list(adjacent_pairs)
        if len(pairs_list) > 20:
            pairs_list = random.sample(pairs_list, 20)
            
        rows_to_calc = []
        cols_to_calc = []
        
        for cid1, cid2 in pairs_list:
            c1_node = temp_solution[cid1]['model']
            c2_node = temp_solution[cid2]['model']
            
            idx_c1 = self.n_idx[c1_node]
            idx_c2 = self.n_idx[c2_node]
            
            nodes_1 = list(temp_solution[cid1]['nodes'])
            indices_1 = [self.n_idx[n] for n in nodes_1]
            rows_to_calc.extend(indices_1)
            cols_to_calc.extend([idx_c2] * len(indices_1))
            
            nodes_2 = list(temp_solution[cid2]['nodes'])
            indices_2 = [self.n_idx[n] for n in nodes_2]
            rows_to_calc.extend(indices_2)
            cols_to_calc.extend([idx_c1] * len(indices_2))

        if rows_to_calc:
            self._ensure_distances(rows_to_calc, cols_to_calc)

        best_merge_pair = None
        min_merge_cost_impact = float('inf')
        
        for cid1, cid2 in pairs_list:
            c1_node = temp_solution[cid1]['model']
            c2_node = temp_solution[cid2]['model']
            
            idx1 = self.n_idx[c1_node]
            idx2 = self.n_idx[c2_node]

            idx_nodes_2 = [self.n_idx[n] for n in temp_solution[cid2]['nodes']]
            cost_2_on_1 = np.sum(self.total_distance[idx_nodes_2, idx1])

            idx_nodes_1 = [self.n_idx[n] for n in temp_solution[cid1]['nodes']]
            cost_1_on_2 = np.sum(self.total_distance[idx_nodes_1, idx2])

            similarity = cost_2_on_1 + cost_1_on_2
            
            if similarity < min_merge_cost_impact:
                min_merge_cost_impact = similarity
                best_merge_pair = (cid1, cid2)

        if not best_merge_pair: return False

        m1, m2 = best_merge_pair
        merged_nodes = temp_solution[m1]['nodes'] | temp_solution[m2]['nodes']
        c_merged, cost_merged = self.update_cluster_center(merged_nodes)
        
        temp_solution[m1] = {'nodes': merged_nodes, 'model': c_merged, 'cost': cost_merged}
        del temp_solution[m2]

        old_total = sum(d['cost'] for d in solution.values())
        new_total = sum(d['cost'] for d in temp_solution.values())
        
        if check_improvement:
            if new_total < old_total: 
                solution.clear(); solution.update(temp_solution)
                self.dirty_clusters.add(worst_cid)
                self.dirty_clusters.add(id_child_b)
                return True
            return False
        else:

            solution.clear(); solution.update(temp_solution)
            self.dirty_clusters.update(temp_solution.keys()) 
            return True
    
    def neighborhood_random_recenter_voronoi(self, solution):
        """
        Destructive shaking operator: discards all current cluster centers, picks K new
        random nodes as centers, and reassigns all nodes via graph Voronoi.
        Args:
            solution: Current solution dict, replaced in place.
        Returns:
            Always True (move is always applied as a shaking perturbation).
        """
        k_clusters = len(solution)
        all_nodes = list(self.G.nodes())
        
        new_centers = random.sample(all_nodes, k_clusters)
        
        new_assign = self._assign_voronoi_on_graph(new_centers)
        new_solution = self.sol_definition_from_dict(new_assign)
        
        solution.clear()
        solution.update(new_solution)
        self.dirty_clusters.update(solution.keys())
        return True

    def refine_boundaries_incremental(self, solution):
        """
        Boundary refinement: for each node on the frontier between clusters, checks if
        moving it to an adjacent cluster reduces its individual loss. Only topologically
        safe moves (preserving cluster connectivity) are applied.
        Only processes clusters marked as dirty since the last call.
        Args:
            solution: Current solution dict, modified in place.
        Returns:
            The updated solution dict.
        """
        if not self.dirty_clusters:
            return solution

        clusters_to_check = set(self.dirty_clusters)
        self.dirty_clusters.clear() 
        
        node_to_cid = {}
        cid_to_center = {}
        
        for cid, data in solution.items():
            cid_to_center[cid] = data['model']
            for node in data['nodes']:
                node_to_cid[node] = cid

        nodes_to_check = set()
        for cid in clusters_to_check:
            if cid not in solution: continue
            for node in solution[cid]['nodes']:
                is_boundary = False
                for nbr in self.G.neighbors(node):
                    nbr_cid = node_to_cid.get(nbr)
                    if nbr_cid is not None and nbr_cid != cid:
                        is_boundary = True
                        break
                if is_boundary:
                    nodes_to_check.add(node)

        improvement_found = False
        
        for node in list(nodes_to_check):
            cid_origin = node_to_cid[node]
            center_origin = cid_to_center[cid_origin]
            
            if node == center_origin: continue 

            best_gain = 0.0
            best_dest_cid = None
            
            neighbors = list(self.G.neighbors(node))
            my_cluster_neighbors = [] 
            candidate_found = False

            idx_n = self.n_idx[node]
            idx_c_orig = self.n_idx[center_origin]
            cost_curr = self.total_distance[idx_n, idx_c_orig]

            if np.isnan(cost_curr):
                X_val = self.GLOBAL_X[idx_n]
                y_val = self.GLOBAL_y[idx_n]
                model_val = self.GLOBAL_MODELS[idx_c_orig]
                cost_curr = np.sum(self.loss_function(X_val, y_val, model_val))
                self.total_distance[idx_n, idx_c_orig] = cost_curr

            for nbr in neighbors:
                nbr_cid = node_to_cid.get(nbr)
                if nbr_cid is None: continue 
                
                if nbr_cid == cid_origin:
                    my_cluster_neighbors.append(nbr)
                else:
                    candidate_found = True
                    center_dest = cid_to_center[nbr_cid]
                    idx_c_dest = self.n_idx[center_dest]
                    
                    cost_dest = self.total_distance[idx_n, idx_c_dest]
                    
                    if np.isnan(cost_dest):
                        X_val = self.GLOBAL_X[idx_n]
                        y_val = self.GLOBAL_y[idx_n]
                        model_val = self.GLOBAL_MODELS[idx_c_dest]
                        cost_dest = np.sum(self.loss_function(X_val, y_val, model_val))
                        self.total_distance[idx_n, idx_c_dest] = cost_dest


                    gain = cost_curr - cost_dest
                    
                    if gain > best_gain:
                        best_gain = gain
                        best_dest_cid = nbr_cid

            if not candidate_found or best_dest_cid is None or best_gain <= 1e-6:
                continue

            safe_move = False
            if len(my_cluster_neighbors) <= 1:
                safe_move = True
            
            elif self._are_neighbors_connected_locally(my_cluster_neighbors):
                safe_move = True
            
            else:
                if self._fast_connectivity_check(solution[cid_origin]['nodes'], 
                                                 node, 
                                                 my_cluster_neighbors, 
                                                 center_origin):
                    safe_move = True

            if safe_move:
                solution[cid_origin]['nodes'].remove(node)
                solution[best_dest_cid]['nodes'].add(node)
                
                node_to_cid[node] = best_dest_cid
                
                self.dirty_clusters.add(cid_origin)
                self.dirty_clusters.add(best_dest_cid)
                
                improvement_found = True

        if improvement_found:
            for cid in self.dirty_clusters:
                if cid in solution and solution[cid]['nodes']:
                    self.update_cluster_center(solution[cid]['nodes'], cluster_id=cid)
                    new_model, new_cost = self.update_cluster_center(solution[cid]['nodes'], cluster_id=cid)
                    solution[cid]['model'] = new_model
                    solution[cid]['cost'] = new_cost
                    
        return solution

    def _are_neighbors_connected_locally(self, neighbors_list):
        """
        Checks whether a list of neighbor nodes form a connected subgraph among themselves.
        Used as a fast O(k²) connectivity check before attempting a node move.
        Args:
            neighbors_list: List of node IDs to check for mutual connectivity.
        Returns:
            True if all nodes in the list are connected to each other, False otherwise.
        """
        if not neighbors_list: return True
        
        neighbors_set = set(neighbors_list)
        start_node = neighbors_list[0]
        
        stack = [start_node]
        visited = {start_node}
        visited_count = 0
        
        while stack:
            curr = stack.pop()
            visited_count += 1
            
            if visited_count == len(neighbors_list):
                return True
            
            for nbr in self.G.neighbors(curr):
                if nbr in neighbors_set and nbr not in visited:
                    visited.add(nbr)
                    stack.append(nbr)
        
        return len(visited) == len(neighbors_list)

    def _fast_connectivity_check(self, cluster_nodes_set, node_removing, local_neighbors, center_node):
        """
        Verifies that each local neighbor of a candidate node can still reach the cluster
        center via BFS after removing that node. Stops early upon confirmation.
        Args:
            cluster_nodes_set: Full set of nodes in the cluster.
            node_removing: The node being considered for removal.
            local_neighbors: Neighbors of node_removing that remain in the cluster.
            center_node: The cluster's representative node.
        Returns:
            True if all local neighbors can still reach the center, False otherwise.
        """        
        verified_neighbors = set()
        
        for start_node in local_neighbors:
            if start_node in verified_neighbors: continue
            if start_node == center_node: continue 
            
            queue = deque([start_node])
            visited_bfs = {start_node}
            found_center = False
            
            while queue:
                curr = queue.popleft()
                if curr == center_node:
                    found_center = True
                    break
                
                if curr in verified_neighbors:
                    found_center = True
                    break
                
                for nbr in self.G.neighbors(curr):
                    if (nbr in cluster_nodes_set) and (nbr != node_removing) and (nbr not in visited_bfs):
                        visited_bfs.add(nbr)
                        queue.append(nbr)
            
            if not found_center:
                return False 
            else:
                verified_neighbors.update(visited_bfs)
                
        return True

    def random_dfs(self, target_graph):
        """
        Generates a random spanning tree of the given graph using DFS from a random root.
        Args:
            target_graph: NetworkX graph to build the tree from.
        Returns:
            Undirected spanning tree (NetworkX graph), or None if the graph has no nodes.
        """
        nodos = list(target_graph.nodes())
        if not nodos: return None 
        
        nodo_raiz = random.choice(nodos)
        
        arbol_dfs = nx.dfs_tree(target_graph, source=nodo_raiz)
        arbol_dfs = arbol_dfs.to_undirected()

        return arbol_dfs

    def random_bfs(self, target_graph):
        """
        Generates a random spanning tree of the given graph using BFS from a random root.
        Args:
            target_graph: NetworkX graph to build the tree from.
        Returns:
            Undirected spanning tree (NetworkX graph), or None if the graph has no nodes.
        """
        nodos = list(target_graph.nodes())
        if not nodos: return None 
        
        nodo_raiz = random.choice(nodos)
        
        arbol_bfs = nx.bfs_tree(target_graph, source=nodo_raiz)
        arbol_bfs = arbol_bfs.to_undirected()

        return arbol_bfs

    def partition_tree(self, tree, n_clusters):
        """
        Cuts a spanning tree into exactly n_clusters components by randomly removing
        (n_clusters - 1) edges.
        Args:
            tree: Undirected spanning tree (NetworkX graph), modified in place.
            n_clusters: Desired number of partitions.
        Returns:
            List of sets, each containing the node IDs of one partition.
        """

        cortes_necesarios = n_clusters - 1
        
        if cortes_necesarios <= 0:
            return list(nx.connected_components(tree))

        aristas_disponibles = list(tree.edges())
        
        if len(aristas_disponibles) < cortes_necesarios:
            return list(nx.connected_components(tree))

        aristas_a_cortar = random.sample(aristas_disponibles, k=cortes_necesarios)
        
        tree.remove_edges_from(aristas_a_cortar)
        
        nuevos_grupos = list(nx.connected_components(tree))
        
        return nuevos_grupos

    def neighborhood_random_spanning_tree(self, solution):
        """
        Destructive shaking operator: builds a random spanning tree (Kruskal with
        random edge weights in (0,1]) and removes k-1 edges at random to produce
        K connected components. Guarantees asymptotic completeness — any valid
        connected partition can be generated with positive probability.
        Args:
            solution: Current solution dict, replaced in place.
        Returns:
            Always True (move is always applied as a shaking perturbation).
        """
        k_clusters = len(solution)

        # Random spanning tree via Kruskal with random edge weights
        edges = [(random.uniform(1e-6, 1), u, v) for u, v in self.G.edges()]
        edges.sort()

        parent = {n: n for n in self.G.nodes()}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(x, y):
            px, py = find(x), find(y)
            if px == py:
                return False
            parent[px] = py
            return True

        spanning_tree_edges = []
        for _, u, v in edges:
            if union(u, v):
                spanning_tree_edges.append((u, v))

        # Remove k-1 random edges to get K components
        edges_to_remove = random.sample(spanning_tree_edges, k_clusters - 1)
        remaining_edges = [e for e in spanning_tree_edges if e not in edges_to_remove]

        # Build adjacency from remaining spanning tree and find components
        adj = {n: set() for n in self.G.nodes()}
        for u, v in remaining_edges:
            adj[u].add(v)
            adj[v].add(u)

        visited = set()
        components = []
        for start in self.G.nodes():
            if start in visited:
                continue
            component = set()
            stack = [start]
            while stack:
                node = stack.pop()
                if node in visited:
                    continue
                visited.add(node)
                component.add(node)
                stack.extend(adj[node] - visited)
            components.append(component)

        # Build solution from components
        new_assign = {i: comp for i, comp in enumerate(components)}
        new_solution = self.sol_definition_from_dict(new_assign)

        solution.clear()
        solution.update(new_solution)
        self.dirty_clusters.update(solution.keys())
        return True

    def _assign_voronoi_on_graph(self, centers_list):
        """
        Assigns each graph node to its nearest center using graph-distance Voronoi
        (multi-source Dijkstra with unit edge weights).
        Args:
            centers_list: List of node IDs to use as cluster seeds.
        Returns:
            Dict {center_index: set_of_assigned_nodes}.
        """

        assignment_sets = {i: set() for i in range(len(centers_list))}
        min_costs = {}
        
        pq = []
        for i, center in enumerate(centers_list):
            heapq.heappush(pq, (0, center, i))
            min_costs[center] = (0, i)
            
        while pq:
            cost, u, center_idx = heapq.heappop(pq)
            if u in min_costs and min_costs[u][0] < cost:
                continue
            
            assignment_sets[center_idx].add(u)
            
            for v in self.G.neighbors(u):
                edge_weight = 1 
                new_cost = cost + edge_weight
                
                if v not in min_costs or new_cost < min_costs[v][0]:
                    min_costs[v] = (new_cost, center_idx)
                    heapq.heappush(pq, (new_cost, v, center_idx))
                    
        return assignment_sets

    def _bfs_check_path(self, available_nodes_set, start_node, target_node):
        """
        Checks whether a path exists between start_node and target_node using only
        nodes within available_nodes_set. Stops as soon as target is reached.
        Args:
            available_nodes_set: Set of nodes that can be traversed.
            start_node: Starting node for the BFS.
            target_node: Goal node to reach.
        Returns:
            True if a path exists, False otherwise.
        """
        if start_node == target_node: return True
        if start_node not in available_nodes_set: return False
        
        queue = [start_node]
        visited = {start_node}
        
        while queue:
            curr = queue.pop(0)
            for nbr in self.G.neighbors(curr):
                if nbr == target_node:
                    return True
                if nbr in available_nodes_set and nbr not in visited:
                    visited.add(nbr)
                    queue.append(nbr)
        return False
    
    def generate_dfs_cut_initial_solution(self, n_clusters, max_retries=50, seed=None):
        """
        Generates a valid initial solution by randomly partitioning a DFS spanning tree
        and selecting the optimal center for each partition.
        
        Args:
            n_clusters: Number of clusters to generate.
            max_retries: Maximum number of random attempts to find a mathematically valid 
                         partition before giving up. Defaults to 50.
            seed: Random seed for reproducibility. Defaults to None.
            
        Returns:
            Solution dict in the standard format, or None if no valid partition was found.
        """
        if seed is not None:
            np.random.seed(seed)      
            random.seed(seed)
        
        for attempt in range(max_retries):
            # Solo usamos DFS
            tree = self.random_dfs(self.G) 
                
            if tree is None: 
                continue
            
            components = self.partition_tree(tree, n_clusters)
            if len(components) != n_clusters: 
                continue
                
            solution = {}
            total_partition_cost = 0
            valid_partition = True
            
            for i, nodes_set in enumerate(components):
                best_center, cost = self.update_cluster_center(nodes_set, cluster_id=i)
                
                # Si el coste es infinito, la partición no es válida para modelar
                if cost == float('inf'):
                    valid_partition = False
                    break
                
                solution[i] = {
                    "nodes": nodes_set,
                    "model": best_center,
                    "cost": cost
                }
                total_partition_cost += cost
            
            # Si todos los clusters de esta partición son válidos, hemos terminado
            if valid_partition:
                return solution
            
        print("Error: No valid initial solution could be found after several tries.")
        return None
    
    def plot_focus_node(self, solution_dict, target_node_id, title="DEBUG MODE"):
        """
        Debug visualization: highlights a single target node with a large red-bordered marker
        while rendering all other nodes as nearly invisible.
        Args:
            solution_dict: Current solution dict used for cluster color assignment.
            target_node_id: The node ID to highlight.
            title: Title of the plot. Defaults to 'MODO DEBUG'.
        """

        cmap = plt.get_cmap('tab20')
        pos = {node: self.G.nodes[node]['location'] for node in self.G.nodes}
        
        bg_nodes = []      
        bg_colors = []
        target_list = [target_node_id] 
        target_color = []

        node_to_cluster = {}
        cluster_ids = list(solution_dict.keys())
        cluster_colors = {cid: cmap(i / len(cluster_ids)) for i, cid in enumerate(cluster_ids)}

        for cid, data in solution_dict.items():
            for n in data['nodes']:
                node_to_cluster[n] = cluster_colors[cid]

        for node in self.G.nodes():
            color = node_to_cluster.get(node, 'lightgray')
            
            if node == target_node_id:
                target_color.append(color)
            else:
                bg_nodes.append(node)
                bg_colors.append(color)

        plt.figure(figsize=(12, 12))
        nx.draw_networkx_edges(self.G, pos, alpha=0.05, edge_color='gray')
        
        nx.draw_networkx_nodes(
            self.G, pos,
            nodelist=bg_nodes,
            node_color=bg_colors,
            node_size=30,      
            alpha=0.1,         
            linewidths=0
        )

        nx.draw_networkx_nodes(
            self.G, pos,
            nodelist=target_list,
            node_color=target_color,
            node_size=1500,        
            alpha=1.0,             
            edgecolors='red',      
            linewidths=5   )        

        labels = {target_node_id: str(target_node_id)}
        nx.draw_networkx_labels(
            self.G, pos,
            labels=labels,
            font_size=16,
            font_weight='bold',
            font_color='black'
        )
        
        cid_found = next((cid for cid, d in solution_dict.items() if target_node_id in d['nodes']), "None")
        plt.title(f"Focus on {target_node_id}\nBelongs to cluster: {cid_found}")
        plt.axis('off')
        plt.show()

    def plot_vns_solution(self, solution_dict, highlight_nodes=None, title="Final VNS solution", mode="solid", test_error = False):
        """
        Visualizes the VNS clustering solution on the graph. Cluster centers are drawn
        with black borders; highlighted nodes are drawn in red. Supports two visual modes.
        Args:
            solution_dict: Solution dict to visualize.
            highlight_nodes: Optional list of node IDs to emphasize with red borders.
            title: Title of the plot. Defaults to 'Final VNS Solution'.
            mode: 'solid' for dense opaque nodes (small/medium graphs) or 'xray' for transparent nodes (large graphs).
            test_error: If True, also computes and shows test cost in the title.
        """

        highlight_set = set(highlight_nodes) if highlight_nodes else set()

        
        if mode == "xray":
            bg_size = 50
            bg_alpha = 0.15
            edge_alpha = 0.2
            show_all_labels = False
        else: 
            bg_size = 150
            bg_alpha = 0.9
            edge_alpha = 0.5
            show_all_labels = True

        cmap = plt.get_cmap('tab20')
        num_clusters = len(solution_dict)
        cluster_ids = list(solution_dict.keys())
        cluster_colors_map = {cid: cmap(i / num_clusters) for i, cid in enumerate(cluster_ids)}

        bg_nodes, bg_colors = [], []
        center_nodes, center_colors = [], []
        hl_nodes, hl_colors = [], []
        labels_to_draw = {}

        node_to_cluster = {}
        for cid, data in solution_dict.items():
            for n in data['nodes']:
                node_to_cluster[n] = cid

        for node in self.G.nodes():
            cid = node_to_cluster.get(node)
            if cid is not None:
                color = cluster_colors_map[cid]
                is_center = (node == solution_dict[cid]['model'])
            else:
                color = 'lightgray'
                is_center = False

            if node in highlight_set:
                hl_nodes.append(node)
                hl_colors.append(color)
                labels_to_draw[node] = str(node) 
            elif is_center:
                center_nodes.append(node)
                center_colors.append(color)
                labels_to_draw[node] = str(node) 
            else:
                bg_nodes.append(node)
                bg_colors.append(color)
                if show_all_labels:
                    labels_to_draw[node] = str(node)

        pos = {node: self.G.nodes[node]['location'] for node in self.G.nodes}

        plt.figure(figsize=(12, 12))
        nx.draw_networkx_edges(self.G, pos, edge_color='lightgray', alpha=edge_alpha)
        
        if bg_nodes:
            nx.draw_networkx_nodes(
                self.G, pos, 
                nodelist=bg_nodes,
                node_color=bg_colors,
                node_size=bg_size,       
                alpha=bg_alpha,         
                linewidths=1 if mode == "solid" else 0, 
                edgecolors='gray' if mode == "solid" else 'none'
            )

        if center_nodes:
            nx.draw_networkx_nodes(
                self.G, pos,
                nodelist=center_nodes,
                node_color=center_colors,
                node_size=300,
                edgecolors='black',
                linewidths=2,
                alpha=1.0 
            )

        if hl_nodes:
            nx.draw_networkx_nodes(
                self.G, pos,
                nodelist=hl_nodes,
                node_color=hl_colors,
                node_size=800,        
                edgecolors='red',     
                linewidths=4,
                alpha=1.0             
            )

        nx.draw_networkx_labels(
            self.G, pos, 
            labels=labels_to_draw, 
            font_size=10 if mode == "solid" else 12, 
            font_weight='bold'
        )

        total_train_cost = sum(d['cost'] for d in solution_dict.values())
        
        if test_error:
            total_test_cost = self.get_global_test_cost(solution_dict)
            cost_str = f"Coste Train: {total_train_cost:.2f} | Coste Test: {total_test_cost:.2f}"
        else:
            cost_str = f"Coste Total: {total_train_cost:.4f}"
            
        if highlight_nodes:
            title += f"\n(Searching: {highlight_nodes})"
            
        plt.title(f"{title}\n{cost_str}")
        plt.axis('off')
        plt.show()

    def get_global_test_cost(self, solution):
        """
        Computes the total out-of-sample loss (SSE) of the solution using each node's held-out test data.
        Each node is evaluated using its cluster representative's model.
        Args:
            solution: Current solution dict.
        Returns:
            Total test loss as a float.
        """
        total_test_cost = 0.0
        
        for cid, data in solution.items():
            center_node = data['model']
            center_idx = self.n_idx[center_node]
            model_jefe = self.GLOBAL_MODELS[center_idx]
            
            for node in data['nodes']:
                idx = self.n_idx[node]
                X_te = self.TEST_X[idx]
                y_te = self.TEST_y[idx]
                
                if len(X_te) > 0:
                    error = np.sum(self.loss_function(X_te, y_te, model_jefe))
                    total_test_cost += error
                    
        return total_test_cost

    def print_model_details(self, solution):
        """
        Prints a formatted summary of each cluster's representative model,
        including its coefficients (linear models) or feature importances (tree-based models).
        Args:
            solution: Current solution dict.
        """
        for cid, data in solution.items():
            center_node_id = data['model'] 
            n_nodes = len(data['nodes'])
            cost = data['cost']
            
            center_idx = self.n_idx[center_node_id]
            real_model = self.GLOBAL_MODELS[center_idx]
            
            if hasattr(real_model, 'steps'):
                real_model = real_model.steps[-1][1]

            betas = "Modelo Opaco"
            intercept = ""
            
            if hasattr(real_model, 'coef_'):
                c_vals = np.array(real_model.coef_).flatten()
                betas_list = np.round(c_vals[:5], 3).tolist()
                
                if len(c_vals) > 5:
                    betas = f"{betas_list[:-1] + ['...']}]".replace("'", "")
                else:
                    betas = str(betas_list)
                
                if hasattr(real_model, 'intercept_'):
                    inter = real_model.intercept_
                    if isinstance(inter, (np.ndarray, list)): 
                        inter = inter[0]
                    intercept = f" | Int={inter:.2f}"
            
            elif hasattr(real_model, 'feature_importances_'):
                importances = np.round(real_model.feature_importances_[:3], 3)
                betas = f"Importancias(top3): {importances.tolist()}"

            print(f" Cluster {cid:02d} (Center: Node {center_node_id:3}): Cost={cost:8.2f} | N_nodes={n_nodes:3d}{intercept} | Coefs={betas}")

    def calculate_beta_recovery_error(self, solution, station_df, metric='mse'):
        """
        Computes the average coefficient recovery error between the cluster representative's
        estimated betas and the true ground-truth betas stored in a reference dataframe.
        Handles sklearn Pipelines with StandardScaler automatically.
        Args:
            solution: Current solution dict.
            station_df: DataFrame with columns 'ID', 'beta_1', 'beta_2', 'beta_3' for ground truth.
            metric: Error metric to use, either 'mse' or 'mae'. Defaults to 'mse'.
        Returns:
            Mean recovery error across all nodes.
        """
        errors = []
        
        for cid, data in solution.items():

            center_node = data['model']
            center_idx = self.n_idx[center_node]
            model_jefe = self.GLOBAL_MODELS[center_idx]
            
            beta_hat = None
            
            if hasattr(model_jefe, 'named_steps') and 'scaler' in model_jefe.named_steps:
                scaler = model_jefe.named_steps['scaler']
                step_name = list(model_jefe.named_steps.keys())[-1]
                regressor = model_jefe.named_steps[step_name]
                
                if hasattr(regressor, 'coef_'):
                    beta_hat = regressor.coef_ / scaler.scale_ if scaler.scale_ is not None else regressor.coef_
            
            elif hasattr(model_jefe, 'coef_'):
                beta_hat = model_jefe.coef_
            
            if beta_hat is None: continue

            for node_id in data['nodes']:
                row = station_df[station_df['ID'] == node_id].iloc[0]
                beta_true = np.array([row['beta_1'], row['beta_2'], row['beta_3']])
                
                diff = beta_hat.flatten() - beta_true.flatten()
                error = np.mean(diff ** 2) if metric == 'mse' else np.mean(np.abs(diff))
                errors.append(error)
                
        return np.mean(errors) if errors else float('nan')

    def validate_ground_truth(self, solution, true_labels, true_betas=None):
        """
        Compares the VNS solution against the true cluster labels using the Hungarian algorithm
        to find the optimal cluster matching. Optionally compares estimated vs true coefficients.
        Args:
            solution: Solution dict returned by VNS.
            true_labels: Dict {node_id: true_cluster_id} with ground-truth assignments.
            true_betas: Optional dict {true_cluster_id: array_of_betas} for coefficient comparison.
        Returns:
            Tuple (mapping, accuracy, total_mae) where mapping is the optimal cluster correspondence.
        """
        pred_clusters = {cid: data['nodes'] for cid, data in solution.items()}
        true_clusters = {}
        for node, t_cid in true_labels.items():
            if t_cid not in true_clusters:
                true_clusters[t_cid] = set()
            true_clusters[t_cid].add(node)
            
        pred_keys = list(pred_clusters.keys())
        true_keys = list(true_clusters.keys())
        
        cost_matrix = np.zeros((len(pred_keys), len(true_keys)))
        for i, p_k in enumerate(pred_keys):
            for j, t_k in enumerate(true_keys):
                intersection = len(pred_clusters[p_k].intersection(true_clusters[t_k]))
                cost_matrix[i, j] = -intersection 
                
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        mapping = {pred_keys[r]: true_keys[c] for r, c in zip(row_ind, col_ind)}
        
        correct_nodes = 0
        total_nodes = len(self.G.nodes)
        
        for p_cid, p_nodes in pred_clusters.items():
            if p_cid in mapping:
                t_cid = mapping[p_cid]
                correct_nodes += len(p_nodes.intersection(true_clusters[t_cid]))
                
        accuracy = correct_nodes / total_nodes
        print("\n --- VALIDATION REPORT (GROUND TRUTH) ---")
        print(f"Accuracy: {accuracy:.1%} ({correct_nodes}/{total_nodes} nodes correctly grouped)")
        
        mae_t = 0
        if true_betas is not None:
            print("\n  Coefs Comparison:")
            for p_cid in pred_keys:
                if p_cid not in mapping:
                    continue
                t_cid = mapping[p_cid]
                
                real_b = np.array(true_betas[t_cid]).flatten()
                
                center_node = solution[p_cid]['model']
                center_idx = self.n_idx[center_node]
                real_model = self.GLOBAL_MODELS[center_idx]
                
                if hasattr(real_model, 'steps'): 
                    real_model = real_model.steps[-1][1]
                    
                if hasattr(real_model, 'coef_'):
                    pred_b = np.array(real_model.coef_).flatten()
                else:
                    pred_b = np.zeros_like(real_b) 
                
                min_len = min(len(real_b), len(pred_b))
                mae = np.mean(np.abs(real_b[:min_len] - pred_b[:min_len]))
                mae_t += mae
                str_real = np.round(real_b[:5], 3).tolist()
                str_pred = np.round(pred_b[:5], 3).tolist()
                
        return mapping, accuracy, mae_t

    def score(self, solution, split='train'):
        """
        Computes the global R² of the solution, using either training or test data.
        Args:
            solution: Current solution dict.
            split: 'train' for in-sample R² or 'test' for out-of-sample R². Defaults to 'train'.
        Returns:
            Global R² score as a float.
        """
        
        y_true_all = []
        y_pred_all = []
                
        for cluster_id, data in solution.items():
            center_node = data['model']
            center_idx = self.n_idx[center_node]
            model_jefe = self.GLOBAL_MODELS[center_idx]
            
            for node in data['nodes']:
                
                if split=='test':
                    idx = self.n_idx[node]
                    X_curr = self.TEST_X[idx]
                    y_curr = self.TEST_y[idx]
                
                else:
                    idx = self.n_idx[node]
                    X_curr = self.GLOBAL_X[idx]
                    y_curr = self.GLOBAL_y[idx]
                
                preds = model_jefe.predict(X_curr)
                
                y_true_all.append(y_curr.flatten())
                y_pred_all.append(preds.flatten())
        
        if not y_true_all: return float('nan')
        return r2_score(np.concatenate(y_true_all), np.concatenate(y_pred_all))
    
class SpatialDP_model_selection:
    def __init__(self, multitask_env):
        """
        Initializes the Dynamic Programming solver for path/cycle-structured graphs.
        Args:
            multitask_env: A fitted MT_model_selection instance providing the graph,
                        distance matrix, and cost computation methods.
        """
        self.env = multitask_env
        self.n = multitask_env.n
        self.ordered_nodes = []
        self.memo_costs = {}
        self.is_cycle = False 

    def validate_and_order(self):
        """
        Detects whether the graph is a simple path or a cycle and orders nodes sequentially.
        This ordering is required for the DP to be applicable.
        Returns:
            True if the graph is a valid path or cycle, False otherwise.
        """
        degrees = [d for n, d in self.env.G.degree()]
        
        self.is_cycle = all(d == 2 for d in degrees)
        
        is_path = (degrees.count(1) == 2 and degrees.count(2) == (self.n - 2))
        
        if not self.is_cycle and not is_path:
            print("DP does not apply: neither segment nor cycle.")
            return False
        start_node = list(self.env.G.nodes())[0]
        
        if is_path:
            candidates = [n for n, d in self.env.G.degree() if d == 1]
            if candidates: start_node = candidates[0]

        path = []
        curr = start_node
        prev = None
        for _ in range(self.n):
            path.append(curr)
            nbrs = [n for n in self.env.G.neighbors(curr) if n != prev]
            if not nbrs: break
            prev, curr = curr, nbrs[0]
            
        self.ordered_nodes = path
        tipo = "CYCLE" if self.is_cycle else "SEGMENT"
        print(f"Structure detected: {tipo} ({len(path)} nodes)")
        return True

    def precompute_costs(self):
        """
        Pre-computes the optimal cost for every possible contiguous node segment [i, j].
        The cost of a segment is the minimum total loss when using the best internal node as representative.
        Results are cached in self.memo_costs keyed by frozenset of node IDs.
        """
        self.memo_costs = {} 
        n_nodes = len(self.ordered_nodes)
        count = 0
        
        for length in range(1, n_nodes + 1):
            for i in range(n_nodes):
                
                if self.is_cycle:
                    indices_seq = [(i + k) % n_nodes for k in range(length)]
                else:
                    if i + length > n_nodes: continue 
                    indices_seq = [i + k for k in range(length)]

                segment_nodes = [self.ordered_nodes[idx] for idx in indices_seq]
                
                nodes_set_key = frozenset(segment_nodes)
                if nodes_set_key in self.memo_costs: continue
                
                idxs_matrix = [self.env.n_idx[n] for n in segment_nodes]
                
                self.env._ensure_distances(idxs_matrix, idxs_matrix)
                
                sub_matrix = self.env.total_distance[np.ix_(idxs_matrix, idxs_matrix)]

                col_sums = np.sum(sub_matrix, axis=0)
                cost = np.min(col_sums)
                
                self.memo_costs[nodes_set_key] = cost
                count += 1
                
        print(f"Pre-calculation completed. {count} evaluated segments.")

    def solve(self, k_clusters=None, lambda_penalty=None):
        """
        Solves the optimal segmentation problem using the pre-computed cost matrix.
        For cycles, tries all N rotations to find the global optimum.
        Args:
            k_clusters: Fixed number of clusters. Use this OR lambda_penalty.
            lambda_penalty: Penalization per cluster (Lagrangian relaxation). Use this OR k_clusters.
        Returns:
            Solution dict in the standard VNS format, or None if no valid solution was found.
        """
        best_points, best_seq = None, None
        min_total = float('inf')
        
        posibles_inicios = range(len(self.ordered_nodes)) if self.is_cycle else [0]
        
        struct_name = "CICLO" if self.is_cycle else "PATH"

        for i in posibles_inicios:
            if self.is_cycle:
                seq = self.ordered_nodes[i:] + self.ordered_nodes[:i]
            else:
                seq = self.ordered_nodes 
            
            n = len(seq)
            
            local_mat = np.full((n, n), np.inf)
            for r in range(n):
                for c in range(r, n):
                    seg_nodes = frozenset(seq[r:c+1])
                    if seg_nodes in self.memo_costs:
                        local_mat[r, c] = self.memo_costs[seg_nodes]
            
            try:
                if k_clusters is not None:
                    points, cost = self._solve_linear_k(n, k_clusters, local_mat)
                elif lambda_penalty is not None:
                    points, cost = self._solve_linear_lambda(n, lambda_penalty, local_mat)
                else: raise ValueError("Falta K o Lambda")
                
                if cost < min_total:
                    min_total = cost
                    best_points = points
                    best_seq = seq
            except ValueError: continue

        if best_seq is None: 
            print("No valid solution was found.")
            return None

        print(f"Optimum found ({struct_name}). Cost: {min_total:.4f}")
        return self._reconstruct(best_seq, best_points)

    def _solve_linear_k(self, n, k, mat):
        """
        Standard DP segmentation with a fixed number of clusters k.
        Finds the minimum-cost partition of n nodes into exactly k contiguous segments.
        Args:
            n: Number of nodes in the sequence.
            k: Number of desired clusters.
            mat: Upper-triangular cost matrix where mat[i, j] is the cost of segment [i..j].
        Returns:
            Tuple (breakpoints_list, total_cost).
        """
        dp = np.full((k + 1, n + 1), float('inf'))
        parent = np.zeros((k + 1, n + 1), dtype=int)
        
        for i in range(1, n + 1): 
            dp[1][i] = mat[0, i-1]
            
        for kk in range(2, k + 1):
            for i in range(1, n + 1):
                for j in range(kk - 1, i):
                    if mat[j, i-1] == float('inf'): continue
                    val = dp[kk-1][j] + mat[j, i-1]
                    if val < dp[kk][i]:
                        dp[kk][i] = val
                        parent[kk][i] = j
                        
        if dp[k][n] == float('inf'): raise ValueError("Inf")
        
        points = []
        curr = n
        for _ in range(k):
            points.append(curr)
            curr = parent[k-_][curr]
        points.append(0)
        return points[::-1], dp[k][n]

    def _solve_linear_lambda(self, n, lam, mat):
        """
        DP segmentation with a per-cluster penalty term (Lagrangian relaxation).
        Finds the minimum-cost partition where each added cluster pays a fixed penalty lambda.
        Args:
            n: Number of nodes in the sequence.
            lam: Penalty added per cluster.
            mat: Upper-triangular cost matrix where mat[i, j] is the cost of segment [i..j].
        Returns:
            Tuple (breakpoints_list, total_cost).
        """
        dp = np.full(n + 1, float('inf'))
        parent = np.zeros(n + 1, dtype=int)
        dp[0] = 0
        
        for i in range(1, n + 1):
            for j in range(i):
                if mat[j, i-1] == float('inf'): continue
                val = dp[j] + mat[j, i-1] + lam
                if val < dp[i]:
                    dp[i] = val
                    parent[i] = j
                    
        if dp[n] == float('inf'): raise ValueError("Inf")
        
        points = []
        curr = n
        while curr > 0:
            points.append(curr)
            curr = parent[curr]
        points.append(0)
        points.reverse()
        return points, dp[n]
    
    def _reconstruct(self, seq, points):
        """
        Reconstructs the standard solution dict from the DP breakpoints.
        Calls update_cluster_center on each segment to identify the optimal representative.
        Args:
            seq: Ordered list of nodes for this rotation/configuration.
            points: List of breakpoint indices delimiting each segment.
        Returns:
            Solution dict {cluster_id: {'nodes': set, 'model': node_id, 'cost': float}}.
        """
        sol = {}
        total_real_cost = 0.0

        for i in range(len(points) - 1):
            nodes = set(seq[points[i]:points[i+1]])

            center_node, cost = self.env.update_cluster_center(nodes)
            
            sol[i] = {
                'nodes': nodes, 
                'model': center_node, 
                'cost': cost
            }
            total_real_cost += cost
            
        return sol