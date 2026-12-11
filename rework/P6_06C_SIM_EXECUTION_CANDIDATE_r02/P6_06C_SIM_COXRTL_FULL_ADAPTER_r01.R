# Full technical CoxRTL fits. Same author transfer_learning in all weighted arms.
# No test survival fields are accepted. A Python-certified density solution is
# supplied as binary theta/weights; verify the objective and KKT in R before use.
a <- commandArgs(trailingOnly=TRUE); stopifnot(length(a)==5L)
vendor<-a[1]; inp<-a[2]; weightsdir<-a[3]; out<-a[4]; seed<-as.integer(a[5])
need<-function(x,msg) if(!isTRUE(x)) stop(msg,call.=FALSE)
options(warn=1)
suppressPackageStartupMessages(library(survival)); suppressPackageStartupMessages(library(glmnet)); suppressPackageStartupMessages(library(foreach))
foreach::registerDoSEQ()
need(as.character(packageVersion('glmnet'))=='5.2','glmnet version changed')
need('cox.ties'%in%names(formals(glmnet::glmnet)),'explicit Breslow ties unavailable')
for(n in c('9_density_opt.R','5_calculate_weights.R','7_transfer_learning.R'))sys.source(file.path(vendor,'CoxRTL','source',n),envir=.GlobalEnv)
seen<-NULL; glm_seen<-list(); nlm<-function(...) { z<-stats::nlm(...); seen<<-z; z }
cv.glmnet<-function(...) {
 z<-glmnet::cv.glmnet(...,cox.ties='breslow')
 j<-which(z$lambda==z$lambda.min)
 glm_seen[[length(glm_seen)+1L]]<<-list(lambda_min=z$lambda.min,jerr=z$glmnet.fit$jerr,
   selected_cv_finite=length(j)==1L&&is.finite(z$cvm[j]))
 z
}
fs<-sprintf('X%02d',1:50)
s<-read.csv(file.path(inp,'source.csv'),check.names=FALSE); t<-read.csv(file.path(inp,'target_train.csv'),check.names=FALSE)
q<-read.csv(file.path(inp,'technical_eval_X_only.csv'),check.names=FALSE)
need(identical(names(s),c(fs,'time','status'))&&identical(names(t),names(s))&&identical(names(q),fs),'input firewall/column order')
xs<-as.matrix(s[,fs]); xt<-as.matrix(t[,fs]); ev<-as.matrix(q)
need(nrow(xs)==186L&&nrow(ev)==500L&&all(is.finite(c(xs,xt,ev,s$time,t$time)))&&all(c(s$time,t$time)>0)&&all(c(s$status,t$status)%in%c(0,1)),'invalid input')
mu<-colMeans(xt); sd0<-sqrt(colMeans(sweep(xt,2,mu,'-')^2)); sd0[sd0<=1e-12]<-1
sc<-function(x)sweep(sweep(x,2,mu,'-'),2,sd0,'/')
xs<-sc(xs);xt<-sc(xt);ev<-sc(ev)
readvec<-function(name,n) { p<-file.path(weightsdir,name);need(file.info(p)$size==n*8,'binary length'); con<-file(p,'rb');on.exit(close(con)); x<-readBin(con,'double',n=n,size=8L,endian='little');need(length(x)==n&&all(is.finite(x)),'binary data');x }
writevec<-function(name,x) { con<-file(file.path(out,name),'wb');on.exit(close(con));writeBin(as.double(x),con,size=8L,endian='little') }
close_num<-function(x,y) length(x)==length(y)&&all(is.finite(c(x,y)))&&all(abs(x-y)<=1e-10+1e-10*abs(y))
calc<-function(x,ref,th) {
 A<-cbind(1,x); B<-cbind(1,ref); vv<-drop(exp(A%*%th)); g<-colMeans(A*vv)-colMeans(B)+0.5*th
 k<-max(ifelse(th==0,pmax(abs(g)-0.5,0),abs(g+0.5*sign(th))))
 obj<-density_opt(A,B,1)(th)
 w<-pmin(pmax(vv,quantile(vv,0.1,type=7)),quantile(vv,0.9,type=7));w<-w/mean(w)
 need(all(is.finite(c(obj,k,w)))&&all(w>0)&&abs(mean(w)-1)<1e-10,'invalid density result')
 list(w=w,objective=as.numeric(obj),kkt=as.numeric(k),ess=sum(w)^2/sum(w^2),max_abs_from_one=max(abs(w-1)))
}
# Original author output retained even if KKT fails, but explicitly labelled.
# Never count an uncertified density as certified, never substitute a fallback.
get_author<-function(x,ref) {
 seen<<-NULL; wlog<-character()
 v<-withCallingHandlers(calculate_weights(x,ref,cv_lambda=FALSE),warning=function(w){wlog<<-c(wlog,conditionMessage(w));invokeRestart('muffleWarning')})
 need(!is.null(seen)&&isTRUE(v$lambda==1)&&length(v$theta)==51L&&all(is.finite(v$theta))&&identical(as.numeric(seen$estimate),as.numeric(v$theta)),'author density invalid')
 u<-calc(x,ref,v$theta); need(close_num(as.numeric(v$w),u$w),'author weight mismatch')
 u$code<-seen$code;u$iterations<-seen$iterations;u$warnings<-wlog;u$certified<-u$kkt<=1e-6
 u$theta_zero_count<-sum(v$theta==0);u
}
get_certified<-function(x,ref,label) {
 th<-readvec(paste0(label,'_theta.bin'),51L); ww<-readvec(paste0(label,'_weights.bin'),nrow(x)); jj<-readvec(paste0(label,'_objective.bin'),1L)
 u<-calc(x,ref,th)
 need(close_num(u$w,ww)&&close_num(u$objective,jj)&&u$kkt<=1e-7,'certified density R/Python mismatch')
 u$certified<-TRUE;u$theta_zero_count<-sum(th==0);u
}
summary_weight<-function(w)w[setdiff(names(w),'w')]
bad_warning<-function(x)grepl('did not converge|non.?convergen|convergence.*not reached|ran out of iterations|infinite coefficient|coefficient.*infinite|singular|numerical error',x,ignore.case=TRUE)
rows<-list()
for(mode in c('NAIVE','AUTHOR_IND','AUTHOR_TRANS','CERTIFIED_IND','CERTIFIED_TRANS')) {
 st<-proc.time()[['elapsed']]; row<-list(mode=mode,status='HOLD',density_certified=NULL,scientific_metrics_computed=FALSE)
 glm_seen<-list();wl<-character();
 tryCatch(withCallingHandlers({
   sw<-tw<-NULL
   if(mode!='NAIVE') {
     trans<-endsWith(mode,'TRANS'); ref<-if(trans)ev else xt; suf<-if(trans)'trans' else 'ind'
     if(startsWith(mode,'AUTHOR')){sw<-get_author(xs,ref);tw<-get_author(xt,ref)}else{
       sw<-get_certified(xs,ref,paste0('source_',suf));tw<-get_certified(xt,ref,paste0('target_',suf))}
     row$source_weight<-summary_weight(sw);row$target_weight<-summary_weight(tw)
     row$density_certified<-isTRUE(sw$certified)&&isTRUE(tw$certified)
     writevec(paste0(mode,'_source_weights.bin'),sw$w);writevec(paste0(mode,'_target_weights.bin'),tw$w)
   }
   b<-as.numeric(transfer_learning(xt,xs,Surv(t$time,t$status),Surv(s$time,s$status),if(is.null(tw))NULL else tw$w,if(is.null(sw))NULL else sw$w,alpha1=0,alpha2=0,lambda1='lambda.min',lambda2='lambda.min',seed=seed,type.measure='deviance'))
   need(length(glm_seen)==2L&&all(vapply(glm_seen,function(g)isTRUE(g$jerr==0)&&is.finite(g$lambda_min)&&isTRUE(g$selected_cv_finite),logical(1))),'glmnet optimization/CV failed')
   need(length(b)==50L&&all(is.finite(b)),'invalid coefficients'); score<-drop(ev%*%b);need(length(score)==500L&&all(is.finite(score)),'invalid score')
   need(!any(bad_warning(wl)),'convergence warning')
   writevec(paste0(mode,'_beta.bin'),b);writevec(paste0(mode,'_score.bin'),score)
   row$status<-if(mode=='NAIVE'||isTRUE(row$density_certified))'VALID_TECHNICAL_FIT' else 'RETURNED_UNCERTIFIED_DENSITY'
   row$constant_prediction<-sd(score)<=1e-12
 },warning=function(w){wl<<-c(wl,conditionMessage(w));invokeRestart('muffleWarning')}),error=function(e){row$error<<-conditionMessage(e)})
 row$warnings<-wl;row$glmnet<-glm_seen;row$seconds<-unname(proc.time()[['elapsed']]-st); rows[[mode]]<-row
}
jsonlite::write_json(list(rows=rows,r_version=R.version.string,glmnet=as.character(packageVersion('glmnet')),seed=seed,heldout_outcomes_used=FALSE),file.path(out,'R_REPORT.json'),auto_unbox=TRUE,pretty=TRUE,digits=16,na='null',null='null')
