##########################
#proximal with l_1 penalty
##########################
prox_l1 <- function(x){
  if(abs(x[1]) < x[2]){
    return(0)
  }else{
    return(x[1]-sign(x[1])*x[2])
  }
}

##########################
#generalized ADMM solver
##########################
ADMM_solver <- function(X,y,initial_beta,H,p=3,lambda_l1=0.1,K=25,n=10,tau=1,C=8,maxit=100){
  theta <- H %x% diag(p) %*% initial_beta 
  threshold <- abs(lambda_l1/theta/tau)
  P = C*diag(K*p)-tau*t(H)%*%H %x% diag(p)
  z <- matrix(rep(0,(dim(H)[1])*p),ncol=1)
  beta <- initial_beta
  
  eps=1
  iter=0
  while(iter < maxit & eps>10^(-5)){
    theta <- matrix(apply(cbind( H %x% diag(p) %*% beta -1/tau*z,threshold),1,prox_l1),
                    ncol=1,byrow=1) # updating theta
    pre_beta <- beta
    beta <- solve(t(X)%*%X/(K*n)+C*diag(K*p))%*% 
      (t(X)%*%y/(K*n)+t(H %x% diag(p))%*%(z+tau*theta)+ P%*% beta)
    z <- z -  tau * (H %x% diag(p) %*% beta- theta)
    eps <- mean((beta-pre_beta)^2)
    iter <- iter+1
  }
  return(list(beta=beta,theta=theta,eps=eps,iter=iter))
}

##########################
#identifying the cluster membership from the adjacency matrix
##########################
find_cluster <- function(S){
  P = S
  R = S
  i = 1
  while(1){
    P = P %*% S
    T_ = R + P
    if (any((T_ == 0)!= (R == 0))){
      R = T_
    }else{
      break
    }
  }
  R <- 1* (R != 0)
  return(R)
}

##########################
#check the graph structure recovering
##########################
compare_network <- function(M,theta,M_link){
  #remove links
  M <- M + t(M)
  M_link[rowSums(theta)!=0,] %>% select(-link) -> M_link_remove
  while(!empty(M_link_remove)){
    M[M_link_remove[1,1],M_link_remove[1,2]] = 0
    M[M_link_remove[1,2],M_link_remove[1,1]] = 0
    M_link_remove <- M_link_remove[-1,]
  }
  
  M <- find_cluster(M)
  diag(M)<-1
  hat_K <- sum(eigen(M)$values>0.1)
  return(list(hat_K=hat_K,M=M))
}


