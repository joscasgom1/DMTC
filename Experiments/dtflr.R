##########################
# DTFLR (Zhang et al., 2024) on the real datasets.
# Same algorithm as functions.R and compare_dtflr_vns.py (local estimates, minimum
# spanning tree of the graph weighted by the distance between local estimates,
# adaptive fused lasso on its edges solved by ADMM, lambda by BIC), with three changes
# that are needed with real data and do not change the method:
#  (1) the nodes can have different numbers of observations: the loss is normalized
#      by the total number of observations instead of K*n;
#  (2) the local estimates are ridge estimates (penalty ridge), since a node can have
#      fewer observations than coefficients;
#  (3) sparse matrices: X'X/N + C*I is block diagonal and is factorized once instead of
#      inverting a dense (K*p)x(K*p) matrix at every iteration.
# Returns, for every lambda of the grid, the number of clusters, the BIC and the
# cluster of every node.
##########################
library(Matrix)
library(ape)

prox_l1_vec <- function(x, thr) sign(x) * pmax(abs(x) - thr, 0)

components <- function(K, edges) {
  lab <- 1:K
  changed <- TRUE
  while (changed) {
    changed <- FALSE
    for (e in seq_len(nrow(edges))) {
      a <- lab[edges[e, 1]]; b <- lab[edges[e, 2]]
      if (a != b) {
        lab[lab == max(a, b)] <- min(a, b)
        changed <- TRUE
      }
    }
  }
  as.integer(factor(lab))
}

dtflr_path <- function(X_list, y_list, A_adj, lambda_grid, ridge, C = 10, tau = 1, maxit = 100) {
  K <- length(X_list)
  p <- ncol(X_list[[1]])
  N <- sum(sapply(y_list, length))
  X <- bdiag(lapply(X_list, as.matrix))
  y <- unlist(lapply(y_list, as.numeric))
  XtX <- crossprod(X)
  Xty <- crossprod(X, y)
  local_beta <- as.numeric(solve(XtX + ridge * Diagonal(K * p), Xty))

  # minimum spanning tree of the graph, weighted by the distance between local models
  model_sim <- as.matrix(dist(matrix(local_beta, nrow = K, byrow = TRUE)))
  M2 <- mst(model_sim + 1000 * (A_adj == 0))
  edges <- which(M2 != 0 & upper.tri(M2), arr.ind = TRUE)
  H <- sparseMatrix(i = rep(1:(K - 1), 2), j = c(edges[, 1], edges[, 2]),
                    x = c(rep(1, K - 1), rep(-1, K - 1)), dims = c(K - 1, K))
  D <- kronecker(H, Diagonal(p))

  A_chol <- Cholesky(forceSymmetric(XtX / N + C * Diagonal(K * p)))
  P <- C * Diagonal(K * p) - tau * crossprod(D)
  theta0 <- as.numeric(D %*% local_beta)
  b_lin <- Xty / N

  out <- list()
  for (lam in lambda_grid) {
    thr <- abs(lam / theta0 / tau)
    beta <- local_beta
    z <- rep(0, length(theta0))
    eps <- 1; iter <- 0
    while (iter < maxit & eps > 1e-5) {
      theta <- prox_l1_vec(as.numeric(D %*% beta) - z / tau, thr)
      pre_beta <- beta
      beta <- as.numeric(solve(A_chol, b_lin + crossprod(D, z + tau * theta) + P %*% beta))
      z <- z - tau * (as.numeric(D %*% beta) - theta)
      eps <- mean((beta - pre_beta)^2)
      iter <- iter + 1
    }
    theta_mat <- matrix(theta, ncol = p, byrow = TRUE)
    kept <- edges[apply(abs(theta_mat) < 1e-6, 1, all), , drop = FALSE]
    membership <- components(K, kept)
    K_hat <- max(membership)
    sse <- mean((y - as.numeric(X %*% beta))^2)
    out[[length(out) + 1]] <- list(lambda = lam, bic = N * log(sse) + log(N) * K_hat * p, membership = membership)
  }
  out
}
