from sklearn.model_selection import train_test_split
import numpy as np
import random
import matplotlib.pyplot as plt
import networkx as nx
import time
import copy
from collections import deque
import colorsys
from sklearn.metrics import r2_score
from scipy.optimize import linear_sum_assignment

class MT_model_building:
    def __init__(self, G, variables, location_info, model_proxy, 
                 test_size=0.2, 
                 val_size=0.2, 
                 validation_strategy="train_naive", 
                 random_state=42,
                 log_transform=False):
        """
        Initializes the global learning environment: splits data per node, sets up
        active data pointers according to the chosen validation strategy, and stores
        node location info in the graph.
        Args:
            G: NetworkX graph where nodes represent spatial units.
            variables: Dict mapping each node to its data as {'X': array, 'y': array}.
            location_info: Dict mapping each node to its (x, y) spatial coordinates.
            model_proxy: A proxy model object with clone(), fit_fast(), fit_precise(), cost(), and predict() methods.
            test_size: Fraction of data held out as the global test set. Defaults to 0.2.
            val_size: Fraction of train data held out as validation (used in 'train_val_split' mode). Defaults to 0.2.
            validation_strategy: Determines what data is used during VNS optimization.
                - 'train_naive': Fits and evaluates on full training set.
                - 'train_val_split': Fits on a sub-train split, evaluates on a sub-validation split.
                - 'train_test_cheat': Fits on train, evaluates on test (data leakage, for reference only).
            random_state: Seed for reproducibility. Defaults to 42.
            log_transform: If True, applies log1p to target values before training. Defaults to False.
        """

        self.G = G
        self.n = len(G.nodes)
        self.validation_strategy = validation_strategy
        self.log_transform = log_transform

        self.n_idx = {node: k for k, node in enumerate(self.G.nodes())}
        self.idx_to_node = {idx: node_id for node_id, idx in self.n_idx.items()}
        self.all_nodes_ordered = list(self.G.nodes())
        self.dirty_clusters = set()

        self.GLOBAL_MODEL_PROXY = model_proxy

        self.STORAGE_X_TRAIN = [None] * self.n
        self.STORAGE_y_TRAIN = [None] * self.n
        self.STORAGE_X_TEST  = [None] * self.n
        self.STORAGE_y_TEST  = [None] * self.n
        
        self.ACTIVE_X_FIT = [None] * self.n   
        self.ACTIVE_y_FIT = [None] * self.n
        self.ACTIVE_X_EVAL = [None] * self.n  
        self.ACTIVE_y_EVAL = [None] * self.n

        print(f"VNS mode: {validation_strategy.upper()}")
        
        for node in self.G.nodes:
            idx = self.n_idx[node]
            
            X_val = np.array(variables[node]["X"])
            y_val = np.array(variables[node]["y"])
            if self.log_transform:
                y_val = np.log1p(y_val)

            self.G.nodes[node]["location"] = location_info[node]
            
            if test_size > 0:
                 X_train, X_test, y_train, y_test = train_test_split(
                            X_val, y_val, test_size=test_size, random_state=random_state)
            else:
                X_train, y_train = X_val, y_val
                X_test,  y_test  = X_val, y_val 
                
            self.STORAGE_X_TRAIN[idx] = X_train
            self.STORAGE_y_TRAIN[idx] = y_train
            self.STORAGE_X_TEST[idx]  = X_test
            self.STORAGE_y_TEST[idx]  = y_test

            if validation_strategy == "train_naive":
                self.ACTIVE_X_FIT[idx] = X_train
                self.ACTIVE_y_FIT[idx] = y_train
                self.ACTIVE_X_EVAL[idx] = X_train
                self.ACTIVE_y_EVAL[idx] = y_train
                
            elif validation_strategy == "train_val_split":
                if len(X_train) > max(15, 5 * X_val.shape[1]):
                    X_sub_train, X_sub_val, y_sub_train, y_sub_val = train_test_split(
                        X_train, y_train, test_size=val_size, random_state=random_state
                    )
                    self.ACTIVE_X_FIT[idx] = X_sub_train
                    self.ACTIVE_y_FIT[idx] = y_sub_train
                    self.ACTIVE_X_EVAL[idx] = X_sub_val
                    self.ACTIVE_y_EVAL[idx] = y_sub_val
                else:
                    self.ACTIVE_X_FIT[idx] = X_train
                    self.ACTIVE_y_FIT[idx] = y_train
                    self.ACTIVE_X_EVAL[idx] = X_train
                    self.ACTIVE_y_EVAL[idx] = y_train

            elif validation_strategy == "train_test_cheat":
                self.ACTIVE_X_FIT[idx] = X_train
                self.ACTIVE_y_FIT[idx] = y_train
                self.ACTIVE_X_EVAL[idx] = X_test
                self.ACTIVE_y_EVAL[idx] = y_test
            
            else:
                raise ValueError("Unkown strategy.")

    def update_cluster_center(self, nodes_set, cluster_id=None):
        """
        Trains a shared model on the pooled data of all nodes in the cluster and
        evaluates it on the active evaluation set. Node order is deterministically
        sorted to ensure reproducibility across VNS and DP calls.
        Args:
            nodes_set: Set of node IDs forming the cluster.
            cluster_id: Optional cluster ID used to mark the cluster as dirty.
        Returns:
            Tuple (trained_proxy, cost).
        """
        nodes_list = sorted(list(nodes_set), key=lambda n: self.n_idx[n])
        
        if not nodes_list: return None, 0.0
        
        X_fit_list = [self.ACTIVE_X_FIT[self.n_idx[n]] for n in nodes_list]
        y_fit_list = [self.ACTIVE_y_FIT[self.n_idx[n]] for n in nodes_list]
        
        X_fit_list = [x for x in X_fit_list if x is not None and len(x) > 0]
        y_fit_list = [y for y in y_fit_list if y is not None and len(y) > 0]
        
        if not X_fit_list: return None, float('inf')
        
        X_cluster_fit = np.vstack(X_fit_list)
        y_cluster_fit = np.concatenate([y.ravel() for y in y_fit_list])
        
        current_proxy = self.GLOBAL_MODEL_PROXY.clone()
        current_proxy.fit_fast(X_cluster_fit, y_cluster_fit)
        
        X_eval_list = [self.ACTIVE_X_EVAL[self.n_idx[n]] for n in nodes_list]
        y_eval_list = [self.ACTIVE_y_EVAL[self.n_idx[n]] for n in nodes_list]
        
        X_eval_list = [x for x in X_eval_list if x is not None and len(x) > 0]
        y_eval_list = [y for y in y_eval_list if y is not None and len(y) > 0]
        
        if not X_eval_list:
            cost = 0.0
        else:
            X_cluster_eval = np.vstack(X_eval_list)
            y_cluster_eval = np.concatenate([y.ravel() for y in y_eval_list])
            cost = current_proxy.cost(X_cluster_eval, y_cluster_eval)
            
        if cluster_id is not None: self.dirty_clusters.add(cluster_id)
        return current_proxy, cost

    def get_global_test_error(self, solution):
        """
        Computes the honest out-of-sample error using the held-out test set (STORAGE_X_TEST),
        independently of the validation strategy used during optimization.
        Args:
            solution: Current solution dict.
        Returns:
            Total test error as a float.
        """
        total_test_error = 0.0
        for cid, data in solution.items():
            proxy = data['model']
            nodes = data['nodes']
            
            X_test_list = [self.STORAGE_X_TEST[self.n_idx[n]] for n in nodes]
            y_test_list = [self.STORAGE_y_TEST[self.n_idx[n]] for n in nodes]
            
            if not X_test_list: continue

            X_cluster_test = np.vstack(X_test_list)
            y_cluster_test = np.concatenate([y.ravel() for y in y_test_list])
            
            total_test_error += proxy.cost(X_cluster_test, y_cluster_test)
            
        return total_test_error

    def VNS(self, initial_solution, max_seconds=60, random_state = 42, report_test=False,  max_no_improve=None, track_convergence=False):
        """
        Runs the Variable Neighborhood Search (VNS) metaheuristic to optimize the clustering.
        After convergence, refits all cluster models using the full training set (fit_precise).
        Args:
            initial_solution: Starting solution dict in the standard format.
            max_seconds: Time budget in seconds. Defaults to 60.
            random_state: Seed for reproducibility. Defaults to 42.
            report_test: If True reports the effect on test set. Default to false
        Returns:
            Best solution dict found, with models refitted on full training data.
        """
        random.seed(random_state)
        np.random.seed(random_state)
        self.dirty_clusters = set()
        k_max = 4
        start_time = time.time()

        current_solution = copy.deepcopy(initial_solution)

        best_solution = copy.deepcopy(current_solution)
        best_cost = sum(d['cost'] for d in best_solution.values())
        convergence_log = [(0.0, best_cost)]
        iteration = 0
        no_improve_iters = 0

        while (time.time() - start_time) < max_seconds:
            if max_no_improve is not None and no_improve_iters >= max_no_improve:
                break
            k = 1
            while k <= k_max:
                if (time.time() - start_time) > max_seconds: break
                
                shaken_solution = copy.deepcopy(current_solution)
                shaking_success = False
                
                # A. SHAKING
                if k == 1:
                    shaking_success = self.neighborhood_teleport_centers(shaken_solution, check_improvement=False)
                elif k == 2:
                    shaking_success = self.neighborhood_split_predictive_merge(shaken_solution, check_improvement=False)
                
                elif k == 3:
                    shaking_success = self.neighborhood_mst_branch_pruning(shaken_solution)

                elif k == 4:
                    shaking_success = self.neighborhood_random_spanning_tree(shaken_solution)

                if not shaking_success:
                    k += 1
                    continue
                shaken_solution = self.local_search(shaken_solution, start_time, max_seconds)
                
                current_cost = sum(d['cost'] for d in current_solution.values())
                new_cost = sum(d['cost'] for d in shaken_solution.values())
                
                if new_cost < current_cost - 1e-5:
                    current_solution = shaken_solution
                    k = 1 
                    if new_cost < best_cost:
                        best_cost = new_cost
                        best_solution = copy.deepcopy(current_solution)
                        elapsed = time.time() - start_time
                        convergence_log.append((elapsed, best_cost))
                        no_improve_iters = 0
                else:
                    k += 1
            
            iteration += 1
            no_improve_iters += 1

        total_time = time.time() - start_time
        
        final_precise_cost = 0.0
        
        for cid, data in best_solution.items():
            nodes_list = list(data['nodes'])
            proxy = data['model']
            
            X_list = [self.STORAGE_X_TRAIN[self.n_idx[n]] for n in nodes_list]
            y_list = [self.STORAGE_y_TRAIN[self.n_idx[n]] for n in nodes_list]
            X_cluster = np.vstack(X_list)
            y_cluster = np.concatenate([y.ravel() for y in y_list])
            
            proxy.fit_precise(X_cluster, y_cluster)
            
            new_cost = proxy.cost(X_cluster, y_cluster)
            best_solution[cid]['cost'] = new_cost
            final_precise_cost += new_cost
        if report_test:    
            print("-" * 60)
            final_test_error = self.get_global_test_error(best_solution)
            
            initial_test_error = self.get_global_test_error(initial_solution) if initial_solution else final_test_error * 1.5 

            print(f"Test comparison (Real Generalization):")
            print(f"Initial (Test): {initial_test_error:.4f}")
            print(f"Final   (Test): {final_test_error:.4f}")
                
            self.print_model_details(best_solution)
            print("-" * 60)

        if track_convergence:
            return best_solution, convergence_log
        return best_solution

    def local_search(self, solution, start_time=None, max_seconds=None):
        """
        Iterative local search that applies grafting, split-and-merge, and boundary
        refinement in cycles until no improvement is found or the cycle limit is reached.
        Args:
            solution: Current solution dict, modified in place.
            start_time: Reference time for the global time budget check.
            max_seconds: Maximum allowed elapsed time in seconds.
        Returns:
            The updated solution dict.
        """
        keep_optimizing = True
        max_cycles = 5 
        cycle = 0
        while keep_optimizing and cycle < max_cycles:
            cycle += 1
            if start_time and max_seconds:
                if (time.time() - start_time) > max_seconds: break

            improvement_in_cycle = False
        
            if self.neighborhood_split_branch_and_graft_global_outliers_first_improvement(solution):
                improvement_in_cycle = True
            
            if start_time and max_seconds and (time.time() - start_time) > max_seconds: break

            if self.neighborhood_split_predictive_merge(solution, check_improvement=True):
                improvement_in_cycle = True

            if start_time and max_seconds and (time.time() - start_time) > max_seconds: break

            cost_before = sum(d['cost'] for d in solution.values())
            solution = self.refine_boundaries_incremental(solution)
            cost_after = sum(d['cost'] for d in solution.values())
            
            if cost_after < cost_before - 1e-5:
                improvement_in_cycle = True
            
            if not improvement_in_cycle:
                keep_optimizing = False
                     
        return solution

    def refine_boundaries_incremental(self, solution):
        """
        Boundary refinement using active evaluation pointers (ACTIVE_X_EVAL).
        For each boundary node in dirty clusters, checks if moving it to an adjacent
        cluster reduces its individual evaluation cost. Only topologically safe moves are applied.
        Args:
            solution: Current solution dict, modified in place.
        Returns:
            The updated solution dict.
        """
        if not self.dirty_clusters: return solution

        clusters_to_check = set(self.dirty_clusters)
        self.dirty_clusters.clear() 
        
        node_to_cid = {}
        for cid, data in solution.items():
            for node in data['nodes']: node_to_cid[node] = cid
        
        nodes_to_check = set()
        for cid in clusters_to_check:
            if cid not in solution: continue
            for node in solution[cid]['nodes']:
                for nbr in self.G.neighbors(node):
                    nbr_cid = node_to_cid.get(nbr)
                    if nbr_cid is not None and nbr_cid != cid:
                        nodes_to_check.add(node)
                        break

        improvement_found = False
        
        for node in list(nodes_to_check):
            cid_origin = node_to_cid[node]
            nodes_in_origin = solution[cid_origin]['nodes']
            if len(nodes_in_origin) <= 2: continue 
            
            anchor_node = next(iter(n for n in nodes_in_origin if n != node))
            idx_n = self.n_idx[node]
            
            X_val = self.ACTIVE_X_EVAL[idx_n]
            y_val = self.ACTIVE_y_EVAL[idx_n]
            
            proxy_origin = solution[cid_origin]['model']
            cost_curr = proxy_origin.cost(X_val, y_val)
            
            best_gain = 0.0
            best_dest_cid = None
            
            neighbors = list(self.G.neighbors(node))
            my_cluster_neighbors = [] 

            for nbr in neighbors:
                nbr_cid = node_to_cid.get(nbr)
                if nbr_cid is None: continue 
                
                if nbr_cid == cid_origin:
                    my_cluster_neighbors.append(nbr)
                else:
                    proxy_dest = solution[nbr_cid]['model']
                    cost_dest = proxy_dest.cost(X_val, y_val)
                    if (cost_curr - cost_dest) > best_gain:
                        best_gain = cost_curr - cost_dest
                        best_dest_cid = nbr_cid
            
            if best_dest_cid is None or best_gain <= 1e-6: continue

            safe_move = False
            if len(my_cluster_neighbors) <= 1: safe_move = True
            elif self._are_neighbors_connected_locally(my_cluster_neighbors): safe_move = True
            else:
                if self._fast_connectivity_check(nodes_in_origin, node, my_cluster_neighbors, anchor_node):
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
                    new_proxy, new_cost = self.update_cluster_center(solution[cid]['nodes'], cluster_id=cid)
                    solution[cid]['model'] = new_proxy
                    solution[cid]['cost'] = new_cost
                    
        return solution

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

        # --- PARAMETERS ---
        n_candidates = 50      
        max_depth = 15         
        # ------------------
        
        node_to_cid = {node: cid for cid, data in solution.items() for node in data['nodes']}
        improvement_found = False
        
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
            
            safe_nodes_to_move = []
            safe_nodes_to_move.append(boundary_node)
            
            for i in range(1, min(len(path)-1, max_depth)):
                current = path[i]
                if mst.degree[current] == 2:
                    safe_nodes_to_move.append(current)
                else:
                    break
            
            cost_origin_curr = solution[cid_origin]['cost']
            cost_dest_curr = solution[cid_dest]['cost']
            base_total = cost_origin_curr + cost_dest_curr
            
            best_move = None
            best_gain = 0.0
            
            current_accum = set()
            for node in safe_nodes_to_move:
                current_accum.add(node)
                
                remaining_origin = nodes_origin - current_accum
                new_dest_nodes = solution[cid_dest]['nodes'] | current_accum
                
                proxy_src_new, cost_src_new = self.update_cluster_center(remaining_origin, cid_origin)
                proxy_tgt_new, cost_tgt_new = self.update_cluster_center(new_dest_nodes, cid_dest)
                
                gain = base_total - (cost_src_new + cost_tgt_new)
                
                if gain > best_gain:
                    best_gain = gain
                    best_move = {
                        'move_nodes': current_accum.copy(),
                        'rem_origin': remaining_origin,
                        'new_dest': new_dest_nodes,
                        'p_src': proxy_src_new, 'c_src': cost_src_new,
                        'p_tgt': proxy_tgt_new, 'c_tgt': cost_tgt_new,
                        'cid_src': cid_origin, 'cid_tgt': cid_dest
                    }
            
            if best_move and best_gain > 1e-5:
                m = best_move
                solution[m['cid_src']]['nodes'] = m['rem_origin']
                solution[m['cid_src']]['model'] = m['p_src']
                solution[m['cid_src']]['cost'] = m['c_src']
                
                solution[m['cid_tgt']]['nodes'] = m['new_dest']
                solution[m['cid_tgt']]['model'] = m['p_tgt']
                solution[m['cid_tgt']]['cost'] = m['c_tgt']
                
                for n in m['move_nodes']:
                    node_to_cid[n] = m['cid_tgt']
                
                self.dirty_clusters.add(m['cid_src'])
                self.dirty_clusters.add(m['cid_tgt'])
                
                return True 
                
        return False

    def neighborhood_teleport_centers(self, solution, check_improvement=True):
        """
        Structural neighborhood operator: merges the two most similar adjacent clusters
        (excluding the worst one) and splits the worst cluster into two using its highest-residual nodes.
        Reassigns all nodes via graph Voronoi.
        Args:
            solution: Current solution dict, modified in place.
            check_improvement: If True, only applies the move if total cost decreases.
        Returns:
            True if the solution was modified, False otherwise.
        """
        cluster_ids = list(solution.keys())
        current_centers_nodes = [next(iter(solution[cid]['nodes'])) for cid in cluster_ids]
        
        if len(cluster_ids) < 3: return False

        adjacent_pairs = set()
        node_to_cid = {n: c for c, d in solution.items() for n in d['nodes']}
        for u, v in self.G.edges():
            if node_to_cid[u] != node_to_cid[v]:
                adjacent_pairs.add(tuple(sorted((node_to_cid[u], node_to_cid[v]))))
        
        worst_cid = max(solution, key=lambda k: solution[k]['cost'])
        
        best_pair = None
        min_sim = float('inf')
        
        for cid1, cid2 in adjacent_pairs:
            if cid1 == worst_cid or cid2 == worst_cid: continue
            
            p1, p2 = solution[cid1]['model'], solution[cid2]['model']
            
            X1 = np.vstack([self.ACTIVE_X_EVAL[self.n_idx[n]] for n in solution[cid1]['nodes']])
            y1 = np.concatenate([self.ACTIVE_y_EVAL[self.n_idx[n]].ravel() for n in solution[cid1]['nodes']])
            X2 = np.vstack([self.ACTIVE_X_EVAL[self.n_idx[n]] for n in solution[cid2]['nodes']])
            y2 = np.concatenate([self.ACTIVE_y_EVAL[self.n_idx[n]].ravel() for n in solution[cid2]['nodes']])
            
            sim = p1.cost(X2, y2) + p2.cost(X1, y1)
            if sim < min_sim:
                min_sim = sim
                best_pair = (cid1, cid2)
        
        if not best_pair: return False
        
        future_centers = [n for i, n in enumerate(current_centers_nodes) 
                          if cluster_ids[i] != best_pair[1] and cluster_ids[i] != worst_cid]
        
        nodes_worst = list(solution[worst_cid]['nodes'])
        worst_proxy = solution[worst_cid]['model']
        
        max_r1, max_r2 = -1, -1
        p_a, p_b = nodes_worst[0], nodes_worst[-1]
        
        for node in nodes_worst:
            idx = self.n_idx[node]
            res = worst_proxy.cost(self.ACTIVE_X_FIT[idx], self.ACTIVE_y_FIT[idx])
            if res > max_r1:
                max_r2, p_b = max_r1, p_a
                max_r1, p_a = res, node
            elif res > max_r2:
                max_r2, p_b = res, node
                
        future_centers.extend([p_a, p_b])
        
        new_assign = self._assign_voronoi_on_graph(future_centers)
        new_solution = self.sol_definition_from_dict(new_assign)
        
        new_total = sum(d['cost'] for d in new_solution.values())
        curr_total = sum(d['cost'] for d in solution.values())
        
        if not check_improvement or new_total < curr_total:
            solution.clear(); solution.update(new_solution)
            self.dirty_clusters.update(new_solution.keys())
            return True
        return False

    def neighborhood_split_predictive_merge(self, solution, check_improvement=True):
        """
        Split & Merge operator: splits the worst cluster into two parts using its
        highest-residual nodes as poles and multi-source BFS, then merges the most
        similar pair of adjacent clusters based on cross-evaluation cost.
        Args:
            solution: Current solution dict, modified in place.
            check_improvement: If True (greedy mode), only applies if cost decreases.
                            If False (shaking mode), always applies.
        Returns:
            True if the solution was modified, False otherwise.
        """

        current_max_id = max(solution.keys()) if solution else 0
        next_new_id = current_max_id + 1

        worst_cid = self._get_fuzzy_candidate(solution)
        worst_data = solution[worst_cid]
        nodes_worst = list(worst_data['nodes'])
        worst_proxy = worst_data['model']
        
        if len(nodes_worst) < 2: return False

        max_err_1 = -1; pole_a = nodes_worst[0]
        max_err_2 = -1; pole_b = nodes_worst[-1]
        
        for node in nodes_worst:
            idx = self.n_idx[node]
            err = worst_proxy.cost(self.ACTIVE_X_FIT[idx], self.ACTIVE_y_FIT[idx])
            if err > max_err_1:
                max_err_2 = max_err_1; pole_b = pole_a
                max_err_1 = err; pole_a = node
            elif err > max_err_2:
                max_err_2 = err; pole_b = node
        
        if pole_a == pole_b: pole_a, pole_b = nodes_worst[0], nodes_worst[-1]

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
        set_b = nodes_worst_set - set_a 
        
        if not set_a or not set_b: return False

        proxy_a, cost_a = self.update_cluster_center(set_a)
        proxy_b, cost_b = self.update_cluster_center(set_b)
        
        temp_solution = copy.deepcopy(solution)
        temp_solution[worst_cid] = {'nodes': set_a, 'model': proxy_a, 'cost': cost_a}
        
        id_child_b = next_new_id
        temp_solution[id_child_b] = {'nodes': set_b, 'model': proxy_b, 'cost': cost_b}
        next_new_id += 1

        node_to_cid = {}
        for cid, data in temp_solution.items():
            for node in data['nodes']: node_to_cid[node] = cid
                
        adjacent_pairs = set()
        for u, v in self.G.edges():
            if u in node_to_cid and v in node_to_cid:
                cid_u, cid_v = node_to_cid[u], node_to_cid[v]
                if cid_u != cid_v:
                    pair = tuple(sorted((cid_u, cid_v)))
                    if pair == tuple(sorted((worst_cid, id_child_b))): continue
                    adjacent_pairs.add(pair)
        
        pairs_list = list(adjacent_pairs)
        if len(pairs_list) > 20: pairs_list = random.sample(pairs_list, 20)
            
        best_merge_pair = None
        min_merge_impact = float('inf')
        
        for cid1, cid2 in pairs_list:
            proxy1 = temp_solution[cid1]['model']
            proxy2 = temp_solution[cid2]['model']
            
            nodes1 = list(temp_solution[cid1]['nodes'])
            nodes2 = list(temp_solution[cid2]['nodes'])
            
            X1 = np.vstack([self.ACTIVE_X_EVAL[self.n_idx[n]] for n in nodes1])
            y1 = np.concatenate([self.ACTIVE_y_EVAL[self.n_idx[n]].ravel() for n in nodes1])
            X2 = np.vstack([self.ACTIVE_X_EVAL[self.n_idx[n]] for n in nodes2])
            y2 = np.concatenate([self.ACTIVE_y_EVAL[self.n_idx[n]].ravel() for n in nodes2])
            
            similarity = proxy1.cost(X2, y2) + proxy2.cost(X1, y1)
            
            if similarity < min_merge_impact:
                min_merge_impact = similarity
                best_merge_pair = (cid1, cid2)

        if not best_merge_pair: return False

        m1, m2 = best_merge_pair
        merged_nodes = temp_solution[m1]['nodes'] | temp_solution[m2]['nodes']
        
        proxy_merged, cost_merged = self.update_cluster_center(merged_nodes)
        
        temp_solution[m1] = {'nodes': merged_nodes, 'model': proxy_merged, 'cost': cost_merged}
        del temp_solution[m2]
        
        old_total = sum(d['cost'] for d in solution.values())
        new_total = sum(d['cost'] for d in temp_solution.values())
        
        if check_improvement:
            if new_total < old_total - 1e-5:
                solution.clear(); solution.update(temp_solution)
                self.dirty_clusters.add(worst_cid)
                self.dirty_clusters.add(id_child_b)
                self.dirty_clusters.add(m1)
                return True
            return False
        else:
            solution.clear(); solution.update(temp_solution)
            self.dirty_clusters.update(temp_solution.keys())
            return True

    def neighborhood_split_branch_and_graft_global_outliers_first_improvement(self, solution):
        """
        First-improvement outlier grafting: identifies nodes with residuals above
        cluster mean + 1.5 std, cuts their subtree from the cluster BFS tree,
        and grafts it into the best neighboring cluster.
        Applies the first valid improving move and returns immediately.
        Uses a tabu list to avoid repeating recent moves.
        Args:
            solution: Current solution dict, modified in place.
        Returns:
            True if a move was applied, False otherwise.
        """
        
        n_global_outliers = 20
        tabu_size = 20

        if not hasattr(self, 'tabu_moves'):
            self.tabu_moves = deque(maxlen=tabu_size)

        all_candidates = []
        
        node_to_cid = {}
        cid_to_best_node = {}
        cid_to_mean_error = {}
        node_error_cache = {}
        
        for cid, data in solution.items():
            proxy = data['model']
            nodes = list(data['nodes'])
            for n in nodes: node_to_cid[n] = cid
            if len(nodes) < 4: continue
            
            cluster_errors = []
            for n in nodes:
                idx = self.n_idx[n]
                err = proxy.cost(self.ACTIVE_X_FIT[idx], self.ACTIVE_y_FIT[idx])
                cluster_errors.append((err, n))
                node_error_cache[n] = err 
            
            if not cluster_errors: continue

            errors_only = [e[0] for e in cluster_errors]
            mean_err = np.mean(errors_only)
            std_err = np.std(errors_only)
            cid_to_mean_error[cid] = mean_err
            
            min_err_idx = np.argmin(errors_only)
            best_node = cluster_errors[min_err_idx][1]
            cid_to_best_node[cid] = best_node
            
            threshold = mean_err + (1.5 * std_err)
            for err, n in cluster_errors:
                if err > threshold and n != best_node:
                    all_candidates.append((err - threshold, n, cid))

        if not all_candidates: return False
        all_candidates.sort(key=lambda x: x[0], reverse=True)
        top_candidates = all_candidates[:n_global_outliers]
        subgraphs_cache = {} 

        for _, outlier_node, source_cid in top_candidates:
            pseudo_center = cid_to_best_node[source_cid]
            nodes_in_cluster = list(solution[source_cid]['nodes'])
            
            if source_cid not in subgraphs_cache:
                subgraphs_cache[source_cid] = self.G.subgraph(nodes_in_cluster)
            subgraph = subgraphs_cache[source_cid]

            try:
                tree = nx.bfs_tree(subgraph, source=pseudo_center)
                path = nx.shortest_path(tree, source=pseudo_center, target=outlier_node)
            except: continue
            
            if len(path) < 2: continue

            cut_node_v = outlier_node
            safe_zone_limit = cid_to_mean_error[source_cid]
            
            for k in range(len(path) - 2, 0, -1):
                curr_node = path[k]
                err_curr = node_error_cache.get(curr_node, float('inf'))
                if err_curr < safe_zone_limit:
                    cut_node_v = path[k+1]
                    break
                else:
                    cut_node_v = curr_node
            
            try: branch_nodes = set(nx.descendants(tree, cut_node_v))
            except: branch_nodes = set()
            branch_nodes.add(cut_node_v)
            core_nodes = set(nodes_in_cluster) - branch_nodes

            if not core_nodes or not branch_nodes: continue

            proxy_core_new, cost_core_new = self.update_cluster_center(core_nodes)

            neighbor_clusters = set()
            for node in branch_nodes:
                for nbr in self.G.neighbors(node):
                    nbr_cid = node_to_cid.get(nbr)
                    if nbr_cid is not None and nbr_cid != source_cid:
                        neighbor_clusters.add(nbr_cid)
            
            if not neighbor_clusters: continue

            lista_vecinos = list(neighbor_clusters)
            random.shuffle(lista_vecinos)

            for nbr_cid in lista_vecinos:
                move_signature = (source_cid, nbr_cid, outlier_node)
                if move_signature in self.tabu_moves: continue

                combined_nodes = solution[nbr_cid]['nodes'] | branch_nodes
                proxy_nbr_sim, cost_nbr_sim = self.update_cluster_center(combined_nodes)
                
                new_cost_partial = cost_core_new + cost_nbr_sim
                old_cost_partial = solution[source_cid]['cost'] + solution[nbr_cid]['cost']
                
                if new_cost_partial < old_cost_partial * 1.01:
                    self.tabu_moves.append(move_signature)
                    solution[source_cid]['nodes'] = core_nodes
                    solution[source_cid]['model'] = proxy_core_new
                    solution[source_cid]['cost'] = cost_core_new
                    solution[nbr_cid]['nodes'] = combined_nodes
                    solution[nbr_cid]['model'] = proxy_nbr_sim
                    solution[nbr_cid]['cost'] = cost_nbr_sim
                    self.dirty_clusters.add(source_cid)
                    self.dirty_clusters.add(nbr_cid)
                    return True 

        return False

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

    def generate_random_initial_solution(self, k_clusters=5, seed=None):
        """
        Generates an initial solution by selecting k random nodes as cluster seeds
        and assigning all nodes via graph Voronoi.
        Args:
            k_clusters: Number of clusters to generate. Defaults to 5.
            seed: Random seed for reproducibility. Defaults to None.
        Returns:
            Solution dict in the standard format.
        """
        rng = random.Random(seed)
        centers = rng.sample(list(self.G.nodes()), k_clusters)
        assign = self._assign_voronoi_on_graph(centers)
        return self.sol_definition_from_dict(assign)

    def generate_dfs_cut_initial_solution(self, k_clusters=5, seed=None):
        """
        Generates an initial solution by building a DFS spanning tree from a random root
        and randomly cutting (k-1) edges to produce k connected components.
        Args:
            k_clusters: Number of clusters to generate. Defaults to 5.
            seed: Random seed for reproducibility. Defaults to None.
        Returns:
            Solution dict in the standard format.
        """
        if seed is not None:
            rng = random.Random(seed)
        else: 
            rng = random.Random(42)
        
        root = rng.choice(list(self.G.nodes()))
        
        tree = nx.dfs_tree(self.G, source=root)
        
        all_tree_edges = list(tree.edges())
        
        num_cuts = k_clusters - 1
        
        if num_cuts >= len(all_tree_edges):
            num_cuts = len(all_tree_edges)
            
        edges_to_cut = rng.sample(all_tree_edges, num_cuts)
        
        tree.remove_edges_from(edges_to_cut)
        
        components = list(nx.weakly_connected_components(tree))
        
        assign = {}
        for i, comp in enumerate(components):
            assign[i] = set(comp)

        return self.sol_definition_from_dict(assign)

    def sol_definition_from_dict(self, assign):
        """
        Converts a raw assignment dict into the standard solution format,
        training a cluster model and computing its cost for each group.
        Args:
            assign: Dict {cluster_id: set_of_nodes}.
        Returns:
            Dict {cluster_id: {'nodes': set, 'model': proxy, 'cost': float}}.
        """
        sol = {}
        for cid, (c_idx, nodes) in enumerate(assign.items()):
            if not nodes: continue
            p, c = self.update_cluster_center(nodes, cluster_id=cid)
            sol[cid] = {'nodes': nodes, 'model': p, 'cost': c}
        self.dirty_clusters = set()
        return sol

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

        # Random spanning tree with random edge weights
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

        # Remove k-1 random edges to get K connected components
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

    def _assign_voronoi_on_graph(self, centers):
        """
        Assigns each graph node to its nearest center using graph-distance Voronoi
        (multi-source Dijkstra with unit edge weights).
        Args:
            centers: List of node IDs to use as cluster seeds.
        Returns:
            Dict {center_index: set_of_assigned_nodes}.
        """
        import heapq
        assign = {i: set() for i in range(len(centers))}
        min_costs = {}
        pq = []
        for i, c in enumerate(centers):
            heapq.heappush(pq, (0, c, i))
            min_costs[c] = (0, i)
        
        while pq:
            cost, u, idx = heapq.heappop(pq)
            if u in min_costs and min_costs[u][0] < cost: continue
            assign[idx].add(u)
            for v in self.G.neighbors(u):
                nc = cost + 1
                if v not in min_costs or nc < min_costs[v][0]:
                    min_costs[v] = (nc, idx)
                    heapq.heappush(pq, (nc, v, idx))
        return assign

    def print_model_details(self, solution):
        """
        Prints a formatted summary of each cluster's model, including coefficients
        (linear models), params (statsmodels), or feature importances (tree-based models).
        Args:
            solution: Current solution dict.
        """
        print("\n --- MODEL CLUSTER DETAILS ---")
        
        for cid, data in solution.items():
            proxy = data['model']
            
            real = None
            if hasattr(proxy, 'base_model'):
                real = proxy.base_model
            elif hasattr(proxy, 'model'):
                real = proxy.model
            
            if real is None:
                real = proxy 

            if hasattr(real, 'steps'):
                real = real.steps[-1][1]

            betas = "N/A"
            intercept = ""
            
            if hasattr(real, 'coef_'):
                b_vals = np.array(real.coef_).flatten()
                betas = np.round(b_vals, 4).tolist()
                if hasattr(real, 'intercept_'):
                    intercept = f" | Int={real.intercept_:.2f}"
            
            elif hasattr(real, 'params'):
                p_vals = np.array(real.params).flatten()
                betas = np.round(p_vals[:30], 4).tolist()

            elif hasattr(real, 'feature_importances_'):
                importances = np.round(real.feature_importances_[:3], 3)
                betas = f"Importancias(top3): {importances.tolist()}"

            print(f" Cluster {cid:02d}: Cost={data['cost']:10.2f} | N_nodes={len(data['nodes']):3d}{intercept} | Coefs={betas}")

    def _get_fuzzy_candidate(self, sol):
        """
        Returns a randomly selected cluster from the top-3 worst clusters by cost.
        This non-deterministic selection helps avoid cycling in the VNS.
        Args:
            sol: Current solution dict.
        Returns:
            Cluster ID of the selected candidate.
        """
        opts = sorted(sol, key=lambda k: sol[k]['cost'], reverse=True)[:3]
        return random.choice(opts)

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
        Verifies that each local neighbor of a candidate node can still reach a reference
        anchor node via BFS after removing that node. Stops early upon confirmation.
        Args:
            cluster_nodes_set: Full set of nodes in the cluster.
            node_removing: The node being considered for removal.
            local_neighbors: Neighbors of node_removing that remain in the cluster.
            center_node: Reference anchor node (typically the cluster center or any interior node).
        Returns:
            True if all local neighbors can still reach the anchor, False otherwise.
        """
        from collections import deque
        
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

    def score(self, solution, split='test'):
        """
        Computes the global R² of the solution using either training or test data.
        If log_transform is active, predictions are inverse-transformed before scoring.
        Args:
            solution: Current solution dict.
            split: 'test' for out-of-sample R² or 'train' for in-sample R². Defaults to 'test'.
        Returns:
            Global R² score as a float.
        """

        y_true_all = []
        y_pred_all = []
        
        if split == 'test':
            storage_X = self.STORAGE_X_TEST
            storage_y = self.STORAGE_y_TEST
        elif split == 'train':
            storage_X = self.STORAGE_X_TRAIN
            storage_y = self.STORAGE_y_TRAIN
        else:
            raise ValueError("Parameter 'split' is either 'test' or 'train'.")

        for cid, data in solution.items():
            model = data['model'] 
            nodes = data['nodes']
            
            for node in nodes:
                idx = self.n_idx[node] 
                
                X_part = storage_X[idx]
                y_part = storage_y[idx]
                
                if X_part is None or len(X_part) == 0:
                    continue

                preds = model.predict(X_part)
                
                y_true_all.append(y_part.flatten())
                y_pred_all.append(preds.flatten())
        
        if not y_true_all:
            return float('nan')

        y_true_total = np.concatenate(y_true_all)
        y_pred_total = np.concatenate(y_pred_all)
        
        if self.log_transform:
            y_true_total = np.expm1(y_true_total)  
            y_pred_total = np.expm1(y_pred_total) 

        return r2_score(y_true_total, y_pred_total)
    
    def rmse_score(self, solution, split='test'):
        """
        Computes the global RMSE of the solution using either training or test data.
        If log_transform is active, predictions are inverse-transformed before scoring.
        Args:
            solution: Current solution dict.
            split: 'test' for out-of-sample RMSE or 'train' for in-sample RMSE. Defaults to 'test'.
        Returns:
            Global RMSE as a float.
        """

        y_true_all = []
        y_pred_all = []

        if split == 'test':
            storage_X = self.STORAGE_X_TEST
            storage_y = self.STORAGE_y_TEST
        elif split == 'train':
            storage_X = self.STORAGE_X_TRAIN
            storage_y = self.STORAGE_y_TRAIN
        else:
            raise ValueError("Parameter'split' is either'test' or 'train'.")

        for cid, data in solution.items():
            model = data['model']
            nodes = data['nodes']

            for node in nodes:
                idx = self.n_idx[node]  

                X_part = storage_X[idx]
                y_part = storage_y[idx]

                if X_part is None or len(X_part) == 0:
                    continue

                preds = model.predict(X_part)

                y_true_all.append(y_part.flatten())
                y_pred_all.append(preds.flatten())

        if not y_true_all:
            return float('nan')

        y_true_total = np.concatenate(y_true_all)
        y_pred_total = np.concatenate(y_pred_all)

        if getattr(self, 'log_transform', False):
            y_true_total = np.expm1(y_true_total)
            y_pred_total = np.expm1(y_pred_total)

        rmse = np.sqrt(np.mean((y_true_total - y_pred_total) ** 2))
        return rmse

    def calculate_beta_recovery_error(self, solution, station_df, metric='mse'):
        """
        Computes the average coefficient recovery error between the cluster model's estimated
        betas and the ground-truth betas in a reference dataframe.
        Handles sklearn Pipelines with StandardScaler (de-standardizes betas automatically).
        Compatible with both Global Learning and Multitask solution formats.
        Args:
            solution: Current solution dict.
            station_df: DataFrame with columns 'ID', 'beta_1', 'beta_2', 'beta_3' for ground truth.
            metric: Error metric, either 'mse' or 'mae'. Defaults to 'mse'.
        Returns:
            Mean recovery error across all nodes.
        """
        errors = []
        
        first_key = next(iter(solution))
        is_multitask = 'model' in solution[first_key] and \
                       isinstance(solution[first_key]['model'], (int, np.integer))
        
        for cid, data in solution.items():
            if is_multitask:
                center_idx = self.n_idx[data['model']]
                raw_model = self.GLOBAL_MODELS[center_idx]
                estimator = raw_model.base_model if hasattr(raw_model, 'base_model') else raw_model
            else:
                proxy = data['model']
                estimator = proxy.base_model if hasattr(proxy, 'base_model') else proxy
            beta_hat = None
            scaler_scale = None
            
            if hasattr(estimator, 'named_steps'):
                for step_name, step in estimator.named_steps.items():
                    if hasattr(step, 'scale_') and step.scale_ is not None:
                        scaler_scale = step.scale_ 
                    if hasattr(step, 'coef_'):
                        beta_hat = step.coef_       
            elif hasattr(estimator, 'coef_'):
                beta_hat = estimator.coef_
            
            if beta_hat is None: continue

            if scaler_scale is not None:
                if beta_hat.shape != scaler_scale.shape:
                    beta_hat = beta_hat.flatten() / scaler_scale.flatten()
                else:
                    beta_hat = beta_hat / scaler_scale
            
            for node_id in data['nodes']:
                try:
                    row = station_df[station_df['ID'] == node_id].iloc[0]
                    beta_true = np.array([row['beta_1'], row['beta_2'], row['beta_3']])
                    
                    diff = beta_hat.flatten() - beta_true.flatten()
                    error = np.mean(diff ** 2) if metric == 'mse' else np.mean(np.abs(diff))
                    errors.append(error)
                except:
                    continue
        
        return np.mean(errors) if errors else float('nan')

    def validate_ground_truth(self, solution, true_labels, true_betas=None):
        """
        Compares the VNS solution against the true cluster labels using the Hungarian algorithm
        to find the optimal cluster matching. Optionally compares estimated vs true coefficients.
        Compatible with both Global Learning and Multitask solution formats.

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
            print("\n  Coeffs comparison:")

            for p_cid in pred_keys:
                if p_cid not in mapping: continue
                t_cid = mapping[p_cid]
                
                real_b = np.array(true_betas[t_cid]).flatten()
                
                proxy = solution[p_cid]['model']
                
                real = None
                if hasattr(proxy, 'base_model'):
                    real = proxy.base_model
                elif hasattr(proxy, 'model'):
                    real = proxy.model
                
                if real is None:
                    real = proxy 
                if hasattr(real, 'steps'):
                    real = real.steps[-1][1]

                if hasattr(real, 'coef_'):
                    pred_b = np.array(real.coef_).flatten()
                elif hasattr(real, 'params'):
                    pred_b = np.array(real.params).flatten()
                else:
                    pred_b = np.zeros_like(real_b) 

                min_len = min(len(real_b), len(pred_b))
                if min_len > 0:
                    mae = np.mean(np.abs(real_b[:min_len] - pred_b[:min_len]))
                else:
                    mae = float('nan')
                mae_t += mae

                str_real = np.round(real_b[:5], 3).tolist()
                str_pred = np.round(pred_b[:5], 3).tolist()
                
                
        return mapping, accuracy, mae_t
   
    def _print_simple_coefs(self, proxy):
        """
        Helper that prints the number of active coefficients and a sample of their values
        for a given proxy model. Supports linear models, pipelines, and tree-based models.
        Args:
            proxy: A fitted proxy model object.
        """
        real = None
        if hasattr(proxy, 'base_model'): real = proxy.base_model
        elif hasattr(proxy, 'model'): real = proxy.model
        else: real = proxy
        
        if hasattr(real, 'steps'): real = real.steps[-1][1]
        
        if hasattr(real, 'coef_'):
            import numpy as np
            c = np.array(real.coef_).flatten()
            non_zeros = np.count_nonzero(c)

    def plot_graph(self, node_size=200, node_color='skyblue', edge_color='gray', with_labels=True, title="Base Graph"):
        """
        Plots the graph using each node's spatial location as position.
        If nodes have a 'group' attribute, colors them by group automatically.
        Args:
            node_size: Size of the nodes in the plot. Defaults to 200.
            node_color: Color(s) for the nodes. Overridden if 'group' attribute exists. Defaults to 'skyblue'.
            edge_color: Color of the edges. Defaults to 'gray'.
            with_labels: Whether to display node IDs. Defaults to True.
            title: Title of the plot. Defaults to 'Graph Base'.
        """
        import matplotlib.pyplot as plt
        pos = {node: self.G.nodes[node]['location'] for node in self.G.nodes}
        groups = nx.get_node_attributes(self.G, 'group')
        if groups:
            unique_groups = sorted(list(set(groups.values())))
            cmap = plt.get_cmap('tab20')
            group_color_map = {g_id: cmap(i / len(unique_groups)) for i, g_id in enumerate(unique_groups)}
            node_color = [group_color_map[groups[n]] for n in self.G.nodes]
        plt.figure(figsize=(10, 8))
        nx.draw(self.G, pos=pos, node_color=node_color, edge_color=edge_color, with_labels=with_labels, node_size=node_size)
        plt.title(title); plt.show()

    def plot_solution(self, solution, title="VNS Solution"):
        """
        Plots the clustering solution on the graph. Each cluster is shown in a distinct color.
        The cluster representative (proxy model holder) is drawn with a larger black-bordered node.
        Args:
            solution: Solution dict to visualize.
            title: Title of the plot. Defaults to 'VNS Solution'.
        """
        import matplotlib.pyplot as plt
        cluster_ids = list(solution.keys())
        cmap = plt.get_cmap('tab20') 
        cluster_colors = {cid: cmap(i / len(cluster_ids)) for i, cid in enumerate(cluster_ids)}
        node_colors = []; node_sizes = []; edge_colors = []
        node_to_cid = {n: cid for cid, data in solution.items() for n in data['nodes']}
        for node in self.G.nodes():
            cid = node_to_cid.get(node)
            if cid is not None:
                c = cluster_colors[cid]
                node_colors.append(c)
                if node == solution[cid]['model']: node_sizes.append(350); edge_colors.append('black')
                else: node_sizes.append(200); edge_colors.append(c)
            else:
                node_colors.append('lightgray'); node_sizes.append(100); edge_colors.append('lightgray')
        pos = {node: self.G.nodes[node]['location'] for node in self.G.nodes}
        plt.figure(figsize=(12, 10))
        nx.draw_networkx_nodes(self.G, pos=pos, node_color=node_colors, node_size=node_sizes, edgecolors=edge_colors, linewidths=1.5)
        nx.draw_networkx_edges(self.G, pos=pos, edge_color='lightgray', alpha=0.5)
        nx.draw_networkx_labels(self.G, pos=pos, font_size=9)
        plt.title(f"{title}\nTotal cost: {sum(d['cost'] for d in solution.values()):.2f}"); plt.axis('off'); plt.show()

    def plot_vns_solution(self, solution_dict, highlight_nodes=None, title="VNS Final Solution", mode="solid", test_error = False):
        """
        Visualizes the VNS clustering solution on the graph. Cluster representatives are drawn
        with black borders; highlighted nodes are drawn in red. Supports two visual modes.
        Args:
            solution_dict: Solution dict to visualize.
            highlight_nodes: Optional list of node IDs to emphasize with red borders.
            title: Title of the plot. Defaults to 'VNS Final Solution'.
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
        
        final_test_error = self.get_global_test_error(solution_dict)
        if test_error:
            cost_str = f"Coste Train: {total_train_cost:.2f} | Coste Test: {final_test_error:.2f}"
        else:
            cost_str = f"Coste Total: {total_train_cost:.4f}"
            
        if highlight_nodes:
            title += f"\n(Searching: {highlight_nodes})"
            
        plt.title(f"{title}\n{cost_str}")
        plt.axis('off')
        plt.show()

    def get_baseline_global_performance(self):
        """
        Trains a single global model on all nodes' training data and evaluates it on all
        test data. Useful as a baseline to compare against the VNS clustered solution.
        Returns:
            Tuple (r2_global, sse_global).
        """
        from sklearn.metrics import r2_score
        import numpy as np


        X_train_all = np.vstack([x for x in self.STORAGE_X_TRAIN if x is not None])
        y_train_all = np.concatenate([y.ravel() for y in self.STORAGE_y_TRAIN if y is not None])
        

        X_test_all = np.vstack([x for x in self.STORAGE_X_TEST if x is not None])
        y_test_all = np.concatenate([y.ravel() for y in self.STORAGE_y_TEST if y is not None])
        

        global_proxy = self.GLOBAL_MODEL_PROXY.clone()
        global_proxy.fit_precise(X_train_all, y_train_all)
        
        y_pred = global_proxy.predict(X_test_all)
        r2_global = r2_score(y_test_all, y_pred)
        sse_global = np.sum((y_test_all - y_pred.ravel())**2)
        
        return r2_global, sse_global
    
class SpatialDP_model_building:
    def __init__(self, multi_task_env):
        """
        Initializes the Dynamic Programming solver for path/cycle-structured graphs.
        Args:
            multi_task_env: A fitted MultiTask_model_building instance providing the graph,
                            data storage, and proxy model.
        """
        self.env = multi_task_env
        self.n = multi_task_env.n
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
            print("Error: Graph is neither a segment nor a cycle.")
            return False

        start_node = list(self.env.G.nodes())[0]
        if is_path:
            start_node = [n for n, d in self.env.G.degree() if d == 1][0]

        path = []
        curr = start_node
        prev = None
        for _ in range(self.n):
            path.append(curr)
            nbrs = [n for n in self.env.G.neighbors(curr) if n != prev]
            if not nbrs: break
            prev, curr = curr, nbrs[0]
            
        self.ordered_nodes = path
        tipo = "CYCLO" if self.is_cycle else "SEGMENT"
        print(f"Structure detected: {tipo} ({len(path)} nodes)")
        return True

    def precompute_test_costs(self, use_precise=False):
        """
        Pre-computes the optimal cost for every possible contiguous node segment [i, j].
        For each segment, fits a proxy model on ACTIVE_X_FIT and evaluates on ACTIVE_X_EVAL.
        Results are cached in self.memo_costs keyed by frozenset of node IDs.
        Args:
            use_precise: If True, uses fit_precise instead of fit_fast. Defaults to False.
        """
        print(f"Calculating costs ({'PRECISE' if use_precise else 'FAST'})...")
        self.memo_costs = {} 
        n_nodes = len(self.ordered_nodes)
        count = 0
        
        for length in range(1, n_nodes + 1):
            for i in range(n_nodes):
                
                if self.is_cycle:
                    indices = [(i + k) % n_nodes for k in range(length)]
                else:
                    if i + length > n_nodes:
                        continue 
                    indices = [i + k for k in range(length)]

                segment_nodes = [self.ordered_nodes[idx] for idx in indices]
                nodes_set_key = frozenset(segment_nodes)
                
                if nodes_set_key in self.memo_costs: continue
                
                nodes_list = sorted(list(segment_nodes), key=lambda x: self.env.n_idx[x])
                
                X_list = [self.env.ACTIVE_X_FIT[self.env.n_idx[x]] for x in nodes_list]
                y_list = [self.env.ACTIVE_y_FIT[self.env.n_idx[x]] for x in nodes_list]
                X_list = [x for x in X_list if x is not None and len(x) > 0]
                y_list = [y for y in y_list if y is not None and len(y) > 0]
                
                cost = float('inf')
                if X_list:
                    try:
                        X_fit = np.vstack(X_list)
                        y_fit = np.concatenate([y.ravel() for y in y_list])
                        
                        proxy = self.env.GLOBAL_MODEL_PROXY.clone()
                        if use_precise: proxy.fit_precise(X_fit, y_fit)
                        else: proxy.fit_fast(X_fit, y_fit)
                        
                        X_e = [self.env.ACTIVE_X_EVAL[self.env.n_idx[x]] for x in nodes_list]
                        y_e = [self.env.ACTIVE_y_EVAL[self.env.n_idx[x]] for x in nodes_list]
                        X_e = [x for x in X_e if x is not None and len(x) > 0]
                        y_e = [y for y in y_e if y is not None and len(y) > 0]
                        
                        if X_e:
                            cost = proxy.cost(np.vstack(X_e), np.concatenate([y.ravel() for y in y_e]))
                        else: cost = 0.0
                    except: cost = float('inf')
                
                if np.isnan(cost): cost = float('inf')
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
            Solution dict in the standard format, or raises ValueError if no valid solution found.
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

        if best_seq is None: raise ValueError("No valid solution found.")
        print(f"Optimum found({struct_name}). Cosst: {min_total:.4f}")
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
        for i in range(1, n + 1): dp[1][i] = mat[0, i-1]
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
        Refits each segment's model using the full training set (STORAGE_X_TRAIN) via fit_precise.
        Args:
            seq: Ordered list of nodes for this rotation/configuration.
            points: List of breakpoint indices delimiting each segment.
        Returns:
            Tuple (solution_dict, total_refined_cost).
        """
        sol = {}
        total_refined_cost = 0.0

        for i in range(len(points) - 1):
            nodes = set(seq[points[i]:points[i+1]])
            
            nodes_list = sorted(list(nodes), key=lambda x: self.env.n_idx[x])
            
            X_fit_list = [self.env.STORAGE_X_TRAIN[self.env.n_idx[x]] for x in nodes_list]
            y_fit_list = [self.env.STORAGE_y_TRAIN[self.env.n_idx[x]] for x in nodes_list]
            
            X_fit_list = [x for x in X_fit_list if x is not None and len(x) > 0]
            y_fit_list = [y for y in y_fit_list if y is not None and len(y) > 0]
            
            proxy = self.env.GLOBAL_MODEL_PROXY.clone()
            cost = 0.0
            
            if X_fit_list:
                X_full = np.vstack(X_fit_list)
                y_full = np.concatenate([y.ravel() for y in y_fit_list])
                
                proxy.fit_precise(X_full, y_full)
                
                cost = proxy.cost(X_full, y_full)
            
            total_refined_cost += cost
            sol[i] = {'nodes': nodes, 'model': proxy, 'cost': cost}
            
        return sol, total_refined_cost
