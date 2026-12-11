# Technical-only author adapter readiness. Original algorithms, with observers.
args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args)==7L)
vendor<-args[1]; input<-args[2]; method<-args[3]; seed<-as.integer(args[4])
out<-args[5]; cache<-args[6]; cell<-as.integer(args[7])
options(warn=1)
need<-function(x,msg) if(!isTRUE(x)) stop(msg,call.=FALSE)
warns<-character(); phasewarn<-list(); cvfits<-list(); cvdiag<-NULL
ans<-list(cell=cell,method=method,seed=seed,status="HOLD",technical_only=TRUE,heldout_outcomes_used=FALSE)
start<-proc.time()[["elapsed"]]
finite_beta<-function(f,p) !isTRUE(f$fail)&&length(coef(f))==p&&all(is.finite(coef(f)))
phase_info<-function() {
  for(e in rev(sys.frames())) if(exists("functext",envir=e,inherits=FALSE)) {
    s<-get("functext",envir=e,inherits=FALSE)
    if(is.character(s)&&length(s)==1L) return(list(phase=sub("<-.*","",s),
      j=get0("lam_idx",envir=e,inherits=FALSE),k=get0("k",envir=e,inherits=FALSE)))
  }
  list(phase="UNKNOWN",j=NULL,k=NULL)
}
bad_warning<-function(x) grepl("did not converge|non.?convergen|convergence.*not reached|ran out of iterations|infinite coefficient|coefficient.*infinite|singular|numerical error",x,ignore.case=TRUE)
# Observer for author CoxTL. No change to the CV objective or selection rule.
observe_cph<-function(f,j,k) {
  cvfits[[length(cvfits)+1L]]<<-list(j=j,k=k,finite=finite_beta(f,50L))
}
capture_cv<-function(e) {
  m<-get0("cv_record",envir=e,inherits=FALSE)
  l<-get0("lam_best",envir=e,inherits=FALSE)
  s<-get0("split_set",envir=e,inherits=FALSE)
  j<-if(is.null(m)) integer() else which.max(rowMeans(m))
  cvdiag<<-list(n_observed=length(cvfits),finite_cv_entries=if(is.null(m)) NULL else sum(is.finite(m)),
    finite_candidate_means=if(is.null(m)) NULL else sum(is.finite(rowMeans(m))),
    selected_index=if(length(j)==1L) j else NULL,
    selected_cv_finite=length(j)==1L&&all(is.finite(m[j,])),
    selected_weight=if(length(l)==1L&&is.finite(l)) l else NULL,
    fold_sizes=if(is.null(s)) NULL else as.integer(table(factor(s,levels=1:5))))
}
# For C++ observers only: count EM returns and their convergence status.
capture_fit<-function(expr) {
  val<-NULL;err<-NULL
  log<-capture.output(tryCatch(val<-force(expr),error=function(e)err<<-conditionMessage(e)))
  obs<-grep("^P6_EM_STATE\\|",log,value=TRUE)
  fields<-strsplit(obs,"|",fixed=TRUE)
  valid<-vapply(fields,function(x)length(x)==4L&&x[2]%in%c("fit","profile")&&x[3]%in%c("0","1"),logical(1))
  if(any(!valid)) stop("Malformed EM observer output")
  kind<-vapply(fields,function(x)x[2],character(1))
  ok<-vapply(fields,function(x)x[3]=="1",logical(1))
  list(value=val,error=err,fit_n=sum(kind=="fit"),fit_ok=sum(kind=="fit"&ok),
    profile_n=sum(kind=="profile"),profile_ok=sum(kind=="profile"&ok),
    author_failure=any(grepl("Nonconvergence|failed due to singular",log,ignore.case=TRUE)),
    variance_warning=any(grepl("variance cannot be estimated",log,ignore.case=TRUE)))
}
fit_valid<-function(x,p) {
  is.null(x$error)&&x$fit_n==1L&&x$fit_ok==1L&&!x$author_failure&&
  length(x$value$beta)==p&&all(is.finite(x$value$beta))&&
  is.matrix(x$value$lambda)&&ncol(x$value$lambda)==2L&&
  all(is.finite(x$value$lambda))&&all(x$value$lambda[,1]>0)&&
  all(x$value$lambda[,2]>=0)&&sum(x$value$lambda[,2])>0
}
# Observing nlm and glmnet does not change their optimization, except explicit Breslow ties.
nlm_seen<-list(); glm_seen<-list()
nlm<-function(...) {
  a<-stats::nlm(...)
  nlm_seen[[length(nlm_seen)+1L]]<<-list(code=a$code,iterations=a$iterations)
  a
}
cv.glmnet<-function(...) {
  a<-glmnet::cv.glmnet(...,cox.ties="breslow")
  glm_seen[[length(glm_seen)+1L]]<<-list(lambda_min=a$lambda.min,
    lambda_1se=a$lambda.1se,jerr=a$glmnet.fit$jerr)
  a
}
tryCatch(withCallingHandlers({
  suppressPackageStartupMessages(library(survival))
  source_d<-read.csv(file.path(input,"source.csv"),check.names=FALSE)
  target_d<-read.csv(file.path(input,"target_train.csv"),check.names=FALSE)
  ev<-as.matrix(read.csv(file.path(input,"technical_eval_X_only.csv"),check.names=FALSE))
  fs<-sprintf("X%02d",1:50)
  need(identical(names(source_d),c(fs,"time","status"))&&identical(names(target_d),names(source_d))&&identical(colnames(ev),fs)&&nrow(source_d)==186L,"strict input firewall")
  p<-ncol(ev);f<-colnames(ev)
  need(p==50L&&nrow(ev)==500L&&identical(f,names(source_d)[seq_len(p)])&&
    identical(f,names(target_d)[seq_len(p)]),"feature mismatch")
  xs<-as.matrix(source_d[,f]);xt<-as.matrix(target_d[,f])
  ts<-source_d$time;ds<-source_d$status;tt<-target_d$time;dt<-target_d$status
  need(all(is.finite(c(xs,xt,ev,ts,tt)))&&all(c(ts,tt)>0)&&all(c(ds,dt)%in%c(0,1)),"invalid inputs")
  mu<-colMeans(xt);sd0<-sqrt(colMeans(sweep(xt,2,mu,"-")^2));sd0[sd0<=1e-12]<-1
  sc<-function(x)sweep(sweep(x,2,mu,"-"),2,sd0,"/")
  xs<-sc(xs);xt<-sc(xt);ev<-sc(ev)
  ans$target_n<-nrow(xt);ans$target_events<-sum(dt)
  set.seed(seed)
  if(method=="CoxRTL") {
    suppressPackageStartupMessages(library(glmnet));suppressPackageStartupMessages(library(foreach))
    foreach::registerDoSEQ()
    need(as.character(packageVersion("glmnet"))=="5.2","glmnet version changed")
    need("cox.ties"%in%names(formals(glmnet::glmnet)),"explicit Cox ties not supported")
    folder<-file.path(vendor,"CoxRTL","source")
    for(n in c("9_density_opt.R","5_calculate_weights.R","7_transfer_learning.R"))sys.source(file.path(folder,n),envir=.GlobalEnv)
    fit_weight<-function(x,ref) {
      n0<-length(nlm_seen)
      a<-calculate_weights(x,ref,cv_lambda=FALSE)
      need(length(nlm_seen)==n0+1L,"weight optimizer observer missing")
      w<-as.numeric(a$w); code<-nlm_seen[[n0+1L]]$code
      # At exactly theta=0 the elastic-net L1 subgradient gives a convex KKT certificate.
      kkt<-all(a$theta==0)&&max(abs(colMeans(x)-colMeans(ref)))<=0.5+1e-10
      need(all(is.finite(w))&&all(w>0)&&length(w)==nrow(x)&&abs(mean(w)-1)<1e-8,"invalid weights")
      need(code%in%c(1,2)||kkt,"density optimizer status not accepted")
      list(w=w,code=code,kkt_zero=kkt,ess=sum(w)^2/sum(w^2),max_abs_from_one=max(abs(w-1)))
    }
    ans$variants<-list();preds<-list()
    for(mode in c("NAIVE","IND","TRANS")) {
      q<-list(mode=mode,status="HOLD");t0<-proc.time()[["elapsed"]]
      g0<-length(glm_seen);w0<-length(warns)
      tryCatch({
        sw<-tw<-NULL
        if(mode!="NAIVE") {
          ref<-if(mode=="IND")xt else ev
          sw<-fit_weight(xs,ref);tw<-fit_weight(xt,ref)
          q$source_weight<-sw[names(sw)!="w"];q$target_weight<-tw[names(tw)!="w"]
        }
        b<-as.numeric(transfer_learning(xt,xs,Surv(tt,dt),Surv(ts,ds),
          if(is.null(tw))NULL else tw$w,if(is.null(sw))NULL else sw$w,
          alpha1=0,alpha2=0,lambda1="lambda.min",lambda2="lambda.min",seed=seed,type.measure="deviance"))
        gi<-glm_seen[seq.int(g0+1L,length(glm_seen))]
        need(length(glm_seen)==g0+2L&&length(gi)==2L&&all(vapply(gi,function(y)
          isTRUE(y$jerr==0)&&length(y$lambda_min)==1L&&is.finite(y$lambda_min),logical(1))),"glmnet invalid optimization")
        need(length(b)==p&&all(is.finite(b))&&all(is.finite(ev%*%b)),"invalid prediction")
        newwarn<-if(length(warns)>w0)warns[seq.int(w0+1L,length(warns))] else character()
        need(!any(bad_warning(newwarn)),"convergence warning in CoxRTL")
        q$glmnet<-gi;q$status<-"VALID_TECHNICAL_FIT";preds[[mode]]<-drop(ev%*%b)
        q$constant_prediction<-sd(preds[[mode]])<=1e-12
      },error=function(e){q$error<<-conditionMessage(e)})
      q$seconds<-unname(proc.time()[["elapsed"]]-t0);ans$variants[[mode]]<-q
    }
    ans$max_abs_score_ind_naive<-if(all(c("IND","NAIVE")%in%names(preds)))max(abs(preds$IND-preds$NAIVE)) else NULL
    ans$max_abs_score_trans_naive<-if(all(c("TRANS","NAIVE")%in%names(preds)))max(abs(preds$TRANS-preds$NAIVE)) else NULL
    ans$status<-"VARIANT_ATTEMPTS_RECORDED"
  } else if(method=="CoxTL_LGD") {
    suppressPackageStartupMessages(library(rms));suppressPackageStartupMessages(library(Hmisc))
    folder<-file.path(vendor,"CoxTL_LGD","source","R")
    sys.source(file.path(folder,"density_opt.R"),envir=.GlobalEnv)
    # Insert observation into a temporary copy only; leave author fit and selection statements unchanged.
    code<-paste(readLines(file.path(folder,"run_CoxTL.R"),warn=FALSE),collapse="\n")
    anchor<-"      cv_record[lam_idx,k]<-"
    need(length(gregexpr(anchor,code,fixed=TRUE)[[1]])==1L&&grepl(anchor,code,fixed=TRUE),"CoxTL observer anchor")
    code<-sub(anchor,paste0("      observe_cph(cox_train,lam_idx,k)\n",anchor),code,fixed=TRUE)
    eval(parse(text=code),envir=.GlobalEnv)
    observer<-run_CoxTL; orig<-as.list(body(observer))
    body(observer)<-as.call(c(list(as.name("{"),quote(on.exit(capture_cv(environment()),add=TRUE))),orig[-1]))
    opt<-stats::nlm(density_opt(cbind(1,xs),cbind(1,xt),1),rep(0,p+1L),iterlim=500)
    need(opt$code%in%c(1,2),"density optimization failed")
    ws<-exp(drop(cbind(1,xs)%*%opt$estimate));need(all(is.finite(ws))&&all(ws>0),"invalid weights")
    st<-data.frame(xt,time=tt,status=dt,R=factor(rep(0,length(tt)),levels=c(0,1)))
    ss<-data.frame(xs,time=ts,status=ds,R=factor(rep(1,length(ts)),levels=c(0,1)))
    model<-observer(st,ss,weights=ws,di=p)
    need(!is.null(cvdiag)&&cvdiag$n_observed==75L&&isTRUE(cvdiag$selected_cv_finite)&&
      length(cvdiag$selected_weight)==1L,"no valid selected CV candidate")
    j<-cvdiag$selected_index
    sel<-Filter(function(y)y$j==j,cvfits)
    need(length(sel)==5L&&all(vapply(sel,function(y)isTRUE(y$finite),logical(1))),"selected CV fit invalid")
    swarn<-Filter(function(y)bad_warning(y$message)&&
      (identical(y$phase,"cox_final")||(identical(y$phase,"cox_train")&&isTRUE(y$j==j))||
       identical(y$phase,"UNKNOWN")),phasewarn)
    need(length(swarn)==0L,"selected CV or final Cox fit convergence warning")
    b<-as.numeric(coef(model));need(finite_beta(model,p)&&all(is.finite(ev%*%b)),"invalid final Cox fit")
    ans$status<-"VALID_TECHNICAL_FIT";ans$constant_prediction<-sd(drop(ev%*%b))<=1e-12
  } else if(method=="POTL_FULL") {
    folder<-file.path(vendor,"POTL","source","application")
    Rcpp::sourceCpp(file.path(folder,"EM_observed.cpp"),cacheDir=cache,rebuild=FALSE,showOutput=FALSE)
    exprs<-parse(file=file.path(folder,"analysis.R"))
    matches<-Filter(function(e)is.call(e)&&length(e)==3L&&is.symbol(e[[1]])&&
      as.character(e[[1]])%in%c("<-","=")&&identical(e[[2]],as.name("cross_valid")),as.list(exprs))
    need(length(matches)==1L,"author cross_valid definition not unique");eval(matches[[1]],envir=.GlobalEnv)
    so<-order(ts);to<-order(tt)
    xs<-xs[so,,drop=FALSE];ts<-ts[so];ds<-ds[so];xt<-xt[to,,drop=FALSE];tt<-tt[to];dt<-dt[to]
    # Constant covariates defined over all observed source and target-training times.
    end<-max(c(ts,tt));raw<-function(x)cbind(seq_len(nrow(x))-1L,0,rep(end,nrow(x)),x)
    datat<-data.frame(time=tt,status=as.integer(dt),xt,check.names=FALSE)
    km<-survfit(Surv(tt,1-dt)~1);kk<-km$surv>0;kmmat<-rbind(c(0,1),cbind(km$time[kk],km$surv[kk]))
    sf<-capture_fit(sourceFit(ts,as.integer(ds),raw(xs),tt,raw(xt),0,20L,verbose=1))
    ans$source<-sf[names(sf)!="value"];need(fit_valid(sf,p),"source EM did not pass")
    S<-as.numeric(sf$value$predSY)
    need(length(S)==length(tt)&&all(is.finite(S))&&all(S>=0&S<=1),"invalid source probabilities")
    grid<-c(0,2^seq(-15,15,1));ans$candidates<-list();loss<-rep(Inf,length(grid))
    for(j in seq_along(grid)) {
      # Match CV folds across all candidates; chosen before scientific fits.
      set.seed(seed);t0<-proc.time()[["elapsed"]]
      rr<-capture_fit(cross_valid(datat,raw(xt),S,rep(1,length(tt)),0,grid[j],kmmat,20L,max(tt)))
      valid<-is.null(rr$error)&&length(rr$value)==1L&&is.finite(rr$value)&&
        rr$fit_n==25L&&rr$fit_ok==25L&&rr$profile_n==25L&&rr$profile_ok==25L&&!rr$author_failure
      if(valid)loss[j]<-rr$value
      q<-rr[names(rr)!="value"];q$xi<-grid[j];q$valid<-valid;q$seconds<-unname(proc.time()[["elapsed"]]-t0)
      ans$candidates[[j]]<-q
    }
    ans$valid_candidates<-sum(is.finite(loss));need(any(is.finite(loss)),"no fully converged tuning candidate")
    j<-which.min(loss);ans$selected_xi<-grid[j]
    # The author prediction.R uses a subset of TRAINING cases as dummy validation
    # to obtain fitted parameters without test outcomes; discard dummy metrics.
    ix<-sort(unique(c(seq_len(min(6L,length(tt))),which(dt==1)[1L],which(dt==0)[1L])))
    need(all(is.finite(ix))&&length(ix)>1L,"dummy validation support")
    ff<-capture_fit(TransFit(tt,as.integer(dt),raw(xt),S,rep(1/length(tt),length(tt)),
      tt[ix],as.integer(dt[ix]),raw(xt[ix,,drop=FALSE]),kmmat,0,20L,grid[j],max(tt),verbose=1))
    ans$final<-ff[names(ff)!="value"];need(fit_valid(ff,p),"final POTL EM did not pass")
    b<-as.numeric(ff$value$beta);need(all(is.finite(ev%*%b)),"invalid risk prediction")
    ans$status<-"VALID_TECHNICAL_FIT";ans$constant_prediction<-sd(drop(ev%*%b))<=1e-12
  } else stop("unknown method")
},warning=function(w) {
  msg<-conditionMessage(w);warns<<-c(warns,msg)
  if(method=="CoxTL_LGD")phasewarn[[length(phasewarn)+1L]]<<-c(phase_info(),list(message=msg))
  invokeRestart("muffleWarning")
}),error=function(e){ans$status<<-"HOLD";ans$error<<-conditionMessage(e)})
if(method=="CoxTL_LGD"){ans$cv<-cvdiag;ans$cv_fit_count<-length(cvfits);ans$warnings_by_phase<-phasewarn}
ans$warnings<-as.list(table(warns));ans$seconds<-unname(proc.time()[["elapsed"]]-start)
ans$R_version<-R.version.string
ans$package_versions<-as.list(vapply(c("survival","glmnet","rms","Hmisc","Rcpp","RcppArmadillo","jsonlite"),
  function(x)if(requireNamespace(x,quietly=TRUE))as.character(packageVersion(x)) else "NOT_INSTALLED",character(1)))
# P6 prediction bridge: export only accepted fits, with no extra fit or metric.
if(ans$status=="VALID_TECHNICAL_FIT" && method %in% c("CoxTL_LGD","POTL_FULL")) {
  need(length(b)==50L&&all(is.finite(b)),"prediction export beta")
  sc_out<-drop(ev%*%b)
  need(length(sc_out)==500L&&all(is.finite(sc_out)),"prediction export score")
  for(nm in c("beta","score")) {
    con<-file(file.path(dirname(out),paste0(nm,".bin")),"wb")
    writeBin(as.double(if(nm=="beta")b else sc_out),con,size=8L,endian="little")
    close(con)
  }
}
jsonlite::write_json(ans,out,auto_unbox=TRUE,pretty=TRUE,null="null",na="null",digits=16)
