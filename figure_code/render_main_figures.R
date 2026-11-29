#!/usr/bin/env Rscript
# R-only rendering of the six submitted figure designs.
# Current locked 1,522-record-run values are checked below; no model is fit.
options(stringsAsFactors=FALSE, warn=1)
suppressPackageStartupMessages(library(grid))
args <- commandArgs(trailingOnly=TRUE)
if(length(args)<2)stop('Usage: Rscript render_main_figures.R INPUT_DIR OUTPUT_DIR [DPI]')
input <- normalizePath(args[1]); output <- args[2]; dir.create(output,recursive=TRUE,showWarnings=FALSE)
dpi <- if(length(args)>2)as.numeric(args[3]) else 600
sf <- grep('^--file=',commandArgs(FALSE),value=TRUE)[1]
scriptdir <- dirname(normalizePath(sub('^--file=','',sf)))
read <- function(n)read.csv(file.path(input,n),check.names=FALSE)
meta_frame <- read('run_metadata.csv'); meta <- as.list(setNames(meta_frame$value, meta_frame$key))
locked_features <- read('locked_features.csv')$feature
# All inputs come from the current final locked analysis folder. This renderer never
# trains an estimator, selects a threshold, or changes model probabilities.
near <- function(a,b,tol=1e-10){stopifnot(all(is.finite(a)),all(is.finite(b)),max(abs(a-b))<tol)}
truth <- function(x)tolower(as.character(x))=='true'
predmetrics <- read('primary_metrics.csv')
stopifnot(nrow(predmetrics)==2L,all(predmetrics$model=='primary_selected'))
val <- predmetrics[predmetrics$split=='validation',,drop=FALSE]
dev <- predmetrics[predmetrics$split=='development_oof',,drop=FALSE]
stopifnot(nrow(val)==1L,nrow(dev)==1L)
test <- read('test_predictions.csv'); oof <- read('development_oof.csv')
stopifnot('probability'%in%names(test),'probability'%in%names(oof))
roc_area <- function(y,p){np<-sum(y==1);nn<-sum(y==0);(sum(rank(p,ties.method='average')[y==1])-np*(np+1)/2)/(np*nn)}
coords <- function(y,p,kind='roc'){
 o<-order(p,decreasing=TRUE);yy<-y[o];pp<-p[o]
 ends<-c(which(diff(pp)!=0),length(pp));tp<-cumsum(yy)[ends];fp<-ends-tp
 if(kind=='roc')return(data.frame(x=c(0,fp/sum(y==0)),y=c(0,tp/sum(y==1))))
 # Increasing recall with precision of the newly included score block.
 data.frame(x=c(0,tp/sum(y==1)),y=c(1,tp/ends))
}
ap_area <- function(y,p){z<-coords(y,p,'pr');sum(diff(z$x)*tail(z$y,-1))}
validate_pred <- function(z,m){
 stopifnot(!anyDuplicated(z$patient_id),all(z$y%in%c(0,1)),all(is.finite(z$probability)),all(z$probability>=0&z$probability<=1))
 near(c(nrow(z),sum(z$y),sum(z$y==0)),as.numeric(m[c('n','cases','controls')]))
 near(roc_area(z$y,z$probability),m$roc_auc);near(ap_area(z$y,z$probability),m$pr_auc)
 yy<-as.integer(z$probability>=m$threshold)
 near(c(sum(z$y==0&yy==0),sum(z$y==0&yy==1),sum(z$y==1&yy==0),sum(z$y==1&yy==1)),as.numeric(m[c('tn','fp','fn','tp')]))
}
validate_pred(test,val);validate_pred(oof,dev)
stopifnot(length(intersect(test$patient_id,oof$patient_id))==0)
curves <- list(development_oof_roc=coords(oof$y,oof$probability),development_oof_pr=coords(oof$y,oof$probability,'pr'),validation_roc=coords(test$y,test$probability),validation_pr=coords(test$y,test$probability,'pr'))
for(n in names(curves)){
 z<-curves[[n]];m<-if(grepl('^validation',n))val else dev
 if(grepl('_roc$',n))near(sum(diff(z$x)*(head(z$y,-1)+tail(z$y,-1))/2),m$roc_auc) else near(sum(diff(z$x)*tail(z$y,-1)),m$pr_auc)
}
rank <- read('algorithm_ranking.csv');rank<-rank[order(-rank$mean_cv_roc_auc),]
stopifnot(nrow(rank)==10L,!anyDuplicated(rank$algorithm),rank$algorithm[1]==meta[['algorithm']])
ten <- read('ten_model_oof.csv');tenroc<-do.call(rbind,lapply(rank$algorithm,function(n){z<-ten[ten$algorithm==n,];stopifnot(setequal(z$patient_id,oof$patient_id),nrow(z)==nrow(oof));auc<-roc_area(z$y,z$probability);near(auc,rank$pooled_oof_auc[match(n,rank$algorithm)]);cbind(algorithm=n,coords(z$y,z$probability))}))
curve <- read('greedy_incremental_auc.csv');curve<-curve[order(curve$k),]
stopifnot(identical(as.integer(curve$k),1:51))
near(curve$mean_auc,rowMeans(curve[paste0('fold',1:5,'_auc')]))
near(curve$sd_auc,apply(curve[paste0('fold',1:5,'_auc')],1,sd))
near(curve$se_auc,curve$sd_auc/sqrt(5))
peak<-curve[which.max(curve$mean_auc),,drop=FALSE];cutoff<-peak$mean_auc-peak$se_auc
chosen<-curve[truth(curve$one_se_selected),,drop=FALSE]
stopifnot(nrow(chosen)==1L,chosen$k==min(curve$k[curve$mean_auc>=cutoff-1e-12]),chosen$k==as.integer(meta[['n_features']]))
selected_features<-head(curve$added,chosen$k);stopifnot(identical(selected_features,locked_features))
srank <- read('cross_fitted_shap_ranking.csv')
slong<-read('cross_fitted_shap_long.csv')
stopifnot(nrow(srank)==51L,nrow(slong)==51L*nrow(oof),!anyDuplicated(paste(slong$patient_id,slong$feature)),setequal(unique(slong$patient_id),oof$patient_id))
recomp<-tapply(abs(slong$shap_value),slong$feature,mean)
near(unname(recomp[srank$feature]),srank$mean_abs_shap)
srank<-srank[srank$feature%in%selected_features,];srank<-srank[order(-srank$mean_abs_shap),]
stopifnot(nrow(srank)==chosen$k,setequal(srank$feature,selected_features))
cal <- read('calibration_points.csv'); dca <- read('dca_coordinates.csv')
if(!'scenario'%in%names(dca))dca$scenario<-ifelse(truth(dca$prior_adjusted),'assumed_target_prevalence_prior_shift','observed_validation_sample')
for(sp in c('development_oof','validation')){
 zz<-cal[cal$split==sp,];pp<-if(sp=='validation')test else oof
 near(sum(zz$n),nrow(pp));near(sum(zz$n*zz$observed)/sum(zz$n),mean(pp$y));near(sum(zz$n*zz$mean_predicted)/sum(zz$n),mean(pp$probability),tol=1e-7)
}
for(i in seq_len(nrow(dca))){z<-dca[i,];pi<-z$target_prevalence;q<-test$probability;if(truth(z$prior_adjusted))q<-plogis(qlogis(pmax(1e-9,pmin(1-1e-9,q)))+qlogis(pi)-qlogis(z$source_prevalence))
 pos<-q>=z$threshold;nb<-pi*mean(pos[test$y==1])-(1-pi)*mean(pos[test$y==0])*z$threshold/(1-z$threshold)
 near(nb,z$model);near(pi-(1-pi)*z$threshold/(1-z$threshold),z$test_all)
}
M<-list(algorithm=meta[['algorithm']],n_features=chosen$k,n_candidates=as.integer(meta[['n_candidates']]),threshold=val$threshold,selected_algorithm_cv_auc=rank$mean_cv_roc_auc[1],cohort_unit=meta[['cohort_unit']],optimized_cv_auc=as.numeric(meta[['mean_15fold_auc']]))
source(file.path(scriptdir,'extra_numeric_checks.R'),local=TRUE)
for(sp in c('development_oof','validation')){m<-predmetrics[predmetrics$split==sp,];for(k in names(m))M[[paste0(sp,'_',k)]]<-m[[k]];M[[paste0(sp,'_prevalence')]]<-m$cases/m$n}
num<-function(n)as.numeric(M[[n]])
plotread<-function(n){key<-sub('\\.csv$','',n);if(key%in%names(curves))curves[[key]] else read(n)}
# Use the Arial outlines supplied with the reference PDFs. System Arial or
# Liberation Sans may be selected by BVI_FIGURE_FONT on another computer.
# Public release: use a locally installed font; no font binaries are bundled.
FONT <- Sys.getenv('BVI_FIGURE_FONT',unset='sans')
ink <- '#263238'; grey <- '#7A8793'
modelcol <- c(LightGBM='#0072B2',XGBoost='#D55E00',GradientBoosting='#009E73',AdaBoost='#CC79A7',RandomForest='#E69F00',MLP='#56B4E9',KNN='#000000',LogisticRegression='#666666',DecisionTree='#8C564B',NaiveBayes='#6F4C9B')
modelname <- c(LightGBM='LightGBM',XGBoost='XGBoost',GradientBoosting='Gradient Boosting',AdaBoost='AdaBoost',RandomForest='Random Forest',MLP='MLP',KNN='KNN',LogisticRegression='Logistic Regression',DecisionTree='Decision Tree',NaiveBayes='Naive Bayes')
featurelabel <- function(f){f[f=='age_num']<-'Age';f[f=='sex_male']<-'Sex';f[f=='RBC_blood']<-'RBC';f[f=='WBC_blood']<-'WBC';f[f=='PCT_plateletcrit']<-'PCT';f}
family <- function(f){z<-rep('CBC',length(f));z[f%in%c('age_num','sex_male')]<-'Demographic';z[f%in%c('GLB','A/G','ALT','AST','GGT','ALP','TP','Alb','T-Bil','D-Bil')]<-'Biochemistry';z[f%in%c('NLR','LMR','PLR','SII','SIRI','NPR','NMR')]<-'Inflammation';z}
familycol <- c(Biochemistry='#476F97',CBC='#6BA185',Demographic='#D96C5F',Inflammation='#9C89B8')

# Geometry uses the submitted PDFs' page points, with y measured from the top.
W<-H<-NA_real_
textp<-function(label,x,y,size=6,col=ink,just='centre',rot=0,face='plain')grid.text(label,x=x/W,y=1-y/H,just=just,rot=rot,gp=gpar(fontfamily=FONT,fontsize=size,col=col,fontface=face,lineheight=1.0))
linep<-function(x,y,col=ink,lwd=.6,lty=1)grid.lines(x=x/W,y=1-y/H,gp=gpar(col=col,lwd=lwd,lty=lty,lineend='butt'))
rectp<-function(r,fill=NA,col=ink,lwd=.6,lty=1)grid.rect(x=mean(r[c(1,3)])/W,y=1-mean(r[c(2,4)])/H,width=(r[3]-r[1])/W,height=(r[4]-r[2])/H,gp=gpar(fill=fill,col=col,lwd=lwd,lty=lty))
dx<-function(v,r,lim)r[1]+(v-lim[1])/diff(lim)*(r[3]-r[1])
dy<-function(v,r,lim)r[4]-(v-lim[1])/diff(lim)*(r[4]-r[2])
panel<-function(r,xlim=c(0,1),ylim=c(0,1),clip=TRUE)pushViewport(viewport(x=r[1]/W,y=1-r[4]/H,width=(r[3]-r[1])/W,height=(r[4]-r[2])/H,just=c('left','bottom'),xscale=xlim,yscale=ylim,clip=if(clip)'on' else 'off'))
linesd<-function(x,y,col,lwd=.8,lty=1)grid.lines(x,y,default.units='native',gp=gpar(col=col,lwd=lwd,lty=lty,lineend='round'))
pointsd<-function(x,y,col,size=1.5,pch=16,fill=col)grid.points(x,y,default.units='native',pch=pch,size=unit(size,'bigpts'),gp=gpar(col=col,fill=fill,lwd=.3))
barp<-function(x0,x1,y0,y1,fill)grid.rect(x=mean(c(x0,x1)),y=mean(c(y0,y1)),width=x1-x0,height=y1-y0,default.units='native',gp=gpar(fill=fill,col=NA))
axisplot<-function(r,xlim=c(0,1),ylim=c(0,1),xt=seq(0,1,.2),yt=seq(0,1,.2),xl=sprintf('%.1f',xt),yl=sprintf('%.1f',yt),xlabel='',ylabel='',title='',size=5,labsize=6,box=TRUE,xlabgap=14,ylabgap=16){
 if(box)rectp(r,col=ink,lwd=.6)
 else {linep(r[c(1,3)],rep(r[4],2),lwd=.35);linep(rep(r[1],2),r[c(2,4)],lwd=.35)}
 for(i in seq_along(xt)){x<-dx(xt[i],r,xlim);linep(c(x,x),c(r[4],r[4]+1.7),lwd=.35);textp(xl[i],x,r[4]+5.1,size)}
 for(i in seq_along(yt)){y<-dy(yt[i],r,ylim);linep(c(r[1]-1.7,r[1]),c(y,y),lwd=.35);textp(yl[i],r[1]-3,y,size,just='right')}
 if(nzchar(xlabel))textp(xlabel,mean(r[c(1,3)]),r[4]+xlabgap,labsize)
 if(nzchar(ylabel))textp(ylabel,r[1]-ylabgap,mean(r[c(2,4)]),labsize,rot=90)
 # No panel titles are added; labels and legends identify each panel.
}
tag<-function(s,x,y)textp(s,x,y,8,just='left')
legendline<-function(x,y,label,col,size=5,lty=1,pch=NULL){linep(c(x,x+10),c(y,y),col,1,lty);if(!is.null(pch)){grid.points((x+5)/W,1-y/H,default.units='npc',pch=pch,size=unit(3,'bigpts'),gp=gpar(col=col,fill=col))};textp(label,x+14,y,size,just='left',col='#000000')}
savefig<-function(name,width,height,draw){
 W<<-width;H<<-height
 formats<-strsplit(Sys.getenv('BVI_FIGURE_FORMATS',unset='pdf,png,tiff'),',',fixed=TRUE)[[1]];stopifnot(length(formats)>0,all(formats%in%c('pdf','png','tiff')))
 for(ext in formats){
  f<-file.path(output,paste0(name,'.',ext))
  if(ext=='pdf')cairo_pdf(f,width=width/72,height=height/72,family=FONT,bg='white',onefile=TRUE)
  if(ext=='png')png(f,width=width/72,height=height/72,units='in',res=dpi,type='cairo',bg='white')
  if(ext=='tiff')tiff(f,width=width/72,height=height/72,units='in',res=dpi,type='cairo',bg='white',compression='lzw')
  grid.newpage();draw();dev.off()
 }
 message('Rendered ',name)
}
rocpr<-function(r,df,kind='roc',col='#0072B2',prevalence=NULL,xlabel='',ylabel='',title='',size=5,labsize=6,xgap=14,ygap=16){
 panel(r)
 if(kind=='roc')linesd(c(0,1),c(0,1),grey,.5,'64') else linesd(c(0,1),rep(prevalence,2),grey,.5,'64')
 if(kind=='roc')linesd(df$x,df$y,col,.9) else {
  # Vertical-then-horizontal through threshold endpoints exactly matches AP.
  xx<-c(df$x[1],as.vector(rbind(head(df$x,-1),tail(df$x,-1))))
  yy<-c(df$y[1],rep(tail(df$y,-1),each=2))
  linesd(xx,yy,col,.9)
 }
 popViewport();axisplot(r,xlabel=xlabel,ylabel=ylabel,title=title,size=size,labsize=labsize,xlabgap=xgap,ylabgap=ygap)
}

figure1<-function(){
 paths<-read.csv(file.path(scriptdir,'assets','flow_paths.csv'));styles<-read.csv(file.path(scriptdir,'assets','flow_styles.csv'),na.strings='')
 for(i in seq_len(nrow(styles))){s<-styles[i,];z<-paths[paths$id==s$id,];gp<-gpar(col=s$color,fill=s$fill,lwd=s$width,lty=if(grepl('2.016',s$dash,fixed=TRUE))'35' else 'solid');if(s$type=='s')grid.lines(z$x/W,1-z$y/H,gp=gp) else grid.polygon(z$x/W,1-z$y/H,gp=gp)}
 unitname<-if('cohort_unit'%in%names(M))M[['cohort_unit']] else 'patients'
 textp(sprintf('Eligible cohort (%s %s)',format(num('development_oof_n')+num('validation_n'),big.mark=',',scientific=FALSE),unitname),75,27,9)
 textp(sprintf('%d demographic and',num('n_candidates')),75,37,7.04);textp('routine blood features',75,45,7.04)
 textp('Frozen grouped split',238,27,9);textp('70% discovery | 30% validation cohort',238,41,7.04)
 textp(sprintf('Discovery cohort (%s %s)',format(num('development_oof_n'),big.mark=',',scientific=FALSE),unitname),136,85,9)
 textp(sprintf('Brucellosis   %d',num('development_oof_cases')),136,99,7.04)
 textp(sprintf('non-brucellosis inflammatory controls   %d',num('development_oof_controls')),136,108,7.04)
 textp(sprintf('Validation cohort (%s %s)',format(num('validation_n'),big.mark=',',scientific=FALSE),unitname),397,85,9)
 textp(sprintf('Brucellosis   %d',num('validation_cases')),397,99,7.04)
 textp(sprintf('non-brucellosis inflammatory controls   %d',num('validation_controls')),397,108,7.04)
 textp('10 algorithms',97,154,9);textp('Grouped 5-fold CV',97,164,7.04);textp('Optuna objective: ROC-AUC',97,174,7.04)
 textp(paste('Selected',M[['algorithm']]),267,154,9);textp(sprintf('CV AUC = %.4f',num('selected_algorithm_cv_auc')),267,164,7.04);textp('Greedy + One-SE',267,174,7.04)
 textp(sprintf('Final %d features',num('n_features')),435,154,9);textp(sprintf('OOF AUC = %.4f',num('development_oof_roc_auc')),435,164,7.04)
 textp('Youden threshold identified',266,223,9);textp(sprintf('Threshold = %.4f',num('threshold')),266,239,7.04)
 textp('Evaluating candidate model',446,223,9);textp(sprintf('ROC-AUC = %.4f',num('validation_roc_auc')),446,233,7.04);textp(sprintf('95%% CI %.4f-%.4f',num('validation_roc_auc_lo'),num('validation_roc_auc_hi')),446,244,7.04)
}
figure2<-function(zero=FALSE){
 tag('A',5,7);tag('B',219.65,7)
 r<-c(25,18,202,153);lo<-if(zero)0 else min(.74,floor((min(rank$mean_cv_roc_auc-rank$sd_cv_roc_auc)-.005)/.025)*.025);hi<-max(.93,ceiling((max(rank$mean_cv_roc_auc+rank$sd_cv_roc_auc)+.013)/.025)*.025)
 yt<-if(zero)seq(0,1,.2) else seq(ceiling(lo/.025)*.025,floor(hi/.025)*.025,.025);if(zero)hi<-1
 panel(r,c(.5,10.5),c(lo,hi));for(i in 1:10){v<-rank$mean_cv_roc_auc[i];s<-rank$sd_cv_roc_auc[i];barp(i-.34,i+.34,lo,v,if(rank$algorithm[i]==M[['algorithm']])'#D96C5F' else '#78A6C8');linesd(c(i,i),c(v-s,v+s),ink,.5);linesd(c(i-.09,i+.09),rep(v-s,2),ink,.5);linesd(c(i-.09,i+.09),rep(v+s,2),ink,.5)};popViewport()
 for(i in seq_along(yt))textp(sprintf(if(zero)'%.1f' else '%.3f',yt[i]),r[1]-2,dy(yt[i],r,c(lo,hi)),5,just='right')
 for(i in 1:10){x<-dx(i,r,c(.5,10.5));textp(sprintf('%.3f',rank$mean_cv_roc_auc[i]),x,dy(rank$mean_cv_roc_auc[i]+rank$sd_cv_roc_auc[i],r,c(lo,hi))-4,5);lab<-if(rank$algorithm[i]=='GradientBoosting')'Gradient Boosting' else rank$algorithm[i];textp(lab,x+1,r[4]+4,5,just='right',rot=48)}
 r<-c(240.405,13.477,394.324,167.396);panel(r);linesd(c(0,1),c(0,1),grey,.45,'64');ten<-tenroc;for(n in rev(rank$algorithm)){z<-ten[ten$algorithm==n,];linesd(z$x,z$y,modelcol[[n]],.8)};popViewport()
 axisplot(r,xlabel='False positive rate (1 - specificity)',ylabel='True positive rate (sensitivity)',size=5,labsize=6,xlabgap=14,ylabgap=16)
 for(i in seq_len(nrow(rank))){row<-(i-1)%/%2;col<-(i-1)%%2;n<-rank$algorithm[i];legendline(296+col*48,138+row*5.35,modelname[[n]],modelcol[[n]],4)}
}
figure3<-function(){
 tag('A',6.85,8);tag('B',176.25,8);tag('C',10.96,169);tag('D',176.03,169)
 r<-c(32.703,18.909,161.285,136.736);xr<-c(.5,51.5)
 yr<-c(floor((min(curve$mean_auc-curve$se_auc)-.005)*20)/20,ceiling((max(curve$mean_auc+curve$se_auc)+.005)*20)/20)
 panel(r,xr,yr)
 grid.polygon(c(curve$k,rev(curve$k)),c(curve$mean_auc-curve$se_auc,rev(curve$mean_auc+curve$se_auc)),default.units='native',gp=gpar(fill='#78A6C838',col=NA))
 linesd(xr,rep(cutoff,2),'#A48BC5',.7,'24')
 linesd(c(chosen$k,chosen$k),c(yr[1],chosen$mean_auc),'#D96C5F',.5,'24')
 linesd(curve$k,curve$mean_auc,'#0A6CA6',.8);pointsd(curve$k,curve$mean_auc,'white',1.6,21,'#D96C5F')
 pointsd(chosen$k,chosen$mean_auc,'#A24136',4,23,'#D96C5F');popViewport()
 regular_xt<-c(10,20,30,40,51);xt<-sort(unique(c(1,chosen$k,regular_xt[abs(regular_xt-chosen$k)>=3])));yt<-seq(yr[1],yr[2],.05)
 axisplot(r,xr,yr,xt,yt,as.character(xt),sprintf('%.2f',yt),xlabel='Features',ylabel='AUC',size=4.8,labsize=6,box=FALSE,xlabgap=18,ylabgap=20)
 legendline(91,110,'Mean ± SE','#0A6CA6',4.6)
 legendline(91,118,'One-SE cutoff','#A48BC5',4.6,'24')
 legendline(91,126,sprintf('Selected (k = %d)',chosen$k),'#D96C5F',4.6,pch=23)
 r<-c(187.1,18.4,332.3,140);n<-nrow(srank);lim<-max(srank$mean_abs_shap)*1.18;panel(r,c(0,lim),c(.5,n+.5));for(i in seq_len(n)){v<-srank$mean_abs_shap[i];barp(0,v,n-i+1-.36,n-i+1+.36,familycol[[family(srank$feature[i])]])};popViewport()
 fsize<-min(6.3,104/n);for(i in seq_len(n)){y<-dy(n-i+1,r,c(.5,n+.5));textp(featurelabel(srank$feature[i]),185,y,fsize,just='right');textp(sprintf('%.3f',srank$mean_abs_shap[i]),dx(srank$mean_abs_shap[i],r,c(0,lim))+1,y,min(5.25,100/n),just='left')}
 xt<-pretty(c(0,lim),5);xt<-xt[xt<=lim];for(v in xt){x<-dx(v,r,c(0,lim));textp(format(v,trim=TRUE,digits=2,nsmall=if(lim<1)1 else 0),x,147,5.25)}
 textp('Mean absolute SHAP value',260,155,6.3)
 present_families<-c('Biochemistry','Demographic','CBC','Inflammation');present_families<-present_families[present_families%in%family(srank$feature)];for(i in seq_along(present_families)){lab<-present_families[i];y<-109+(i-1)*9.4;rectp(c(274,y-3,284,y+3),familycol[[lab]],NA);textp(lab,287,y,5,just='left')}
 rocpr(c(30.117,176.928,164.566,285.306),plotread('development_oof_roc.csv'),xlabel='False positive rate',ylabel='True positive rate',title='ROC curve',size=4.94,labsize=6,xgap=11,ygap=18)
 textp(sprintf('AUC = %.4f',num('development_oof_roc_auc')),155,274,6,just='right')
 rocpr(c(197.866,176.928,332.315,285.306),plotread('development_oof_pr.csv'),'pr',prevalence=num('development_oof_prevalence'),xlabel='Recall',ylabel='Precision',title='Precision-recall curve',size=4.94,labsize=6,xgap=11,ygap=18)
 textp(sprintf('AP = %.4f',num('development_oof_pr_auc')),325,274,6,just='right')
}
figure4<-function(zero=FALSE){
 tag('A',14.77,7.5);tag('B',219.17,7.5);tag('C',15.37,172.6);tag('D',219.76,172.6)
 rocpr(c(40.722,16.376,202.827,138.511),plotread('validation_roc.csv'),col='#08799A',xlabel='False positive rate (1 - specificity)',ylabel='Sensitivity',title='Internal validation ROC',size=5.78,labsize=6.72,xgap=15,ygap=23)
 textp(sprintf('AUC = %.3f (95%% CI %.3f-%.3f)',num('validation_roc_auc'),num('validation_roc_auc_lo'),num('validation_roc_auc_hi')),196.5,121,5.12,just='right')
 rocpr(c(236.144,16.376,398.249,138.511),plotread('validation_pr.csv'),'pr',col='#2F855A',prevalence=num('validation_prevalence'),xlabel='Recall',ylabel='Precision',title='Internal validation precision-recall',size=5.78,labsize=6.72,xgap=15,ygap=20)
 textp(sprintf('AP = %.3f (95%% CI %.3f-%.3f)',num('validation_pr_auc'),num('validation_pr_auc_lo'),num('validation_pr_auc_hi')),395.2,122,5.12,just='right');textp(sprintf('B prevalence = %.3f',num('validation_prevalence')),395.2,130.5,5.12,just='right')
 r<-c(40.7,179.3,202.8,301.4);v<-c(num('validation_tn'),num('validation_fp'),num('validation_fn'),num('validation_tp'));colors<-colorRamp(c('#F3F8FC','#173F75'))((v-min(v))/(max(v)-min(v)+1e-20));cols<-rgb(colors,maxColorValue=255)
 for(i in 1:4){row<-(i-1)%/%2;cl<-(i-1)%%2;x0<-r[1]+cl*diff(r[c(1,3)])/2;y0<-r[2]+row*diff(r[c(2,4)])/2;rectp(c(x0,y0,x0+81.05,y0+61.05),cols[i],'white',1.9);textp(v[i],x0+40.525,y0+30.525,10,if(v[i]>max(v)*.62)'white' else ink)}
 textp('Control',38,210,6,just='right');textp('Brucellosis',38,271,6,just='right');textp('Control',81.2,305,6);textp('Brucellosis',162.3,305,6);textp('Predicted class',121.75,320,6);textp('Actual class',12,240,6,rot=90)
 r<-c(236.144,179.213,398.249,301.348);keys<-c('accuracy','sensitivity','specificity','ppv','npv','f1','balanced_accuracy');labels<-c('Accuracy','Sensitivity','Specificity','PPV','NPV','F1','Balanced accuracy');a<-sapply(keys,function(k)num(paste0('development_oof_',k)));b<-sapply(keys,function(k)num(paste0('validation_',k)));lo<-if(zero)0 else min(.65,floor(min(a,b)*20)/20);hi<-if(zero)1 else max(.91,ceiling(max(a,b)*20)/20+.01)
 panel(r,c(.5,7.5),c(lo,hi));for(i in 1:7){barp(i-.36,i-.02,lo,a[i],'#4C78A8');barp(i+.02,i+.36,lo,b[i],'#D96C5F')};popViewport();rectp(r,col=ink,lwd=.6)
 yt<-if(zero)seq(0,1,.2) else seq(lo,floor(hi*20)/20,.05);for(v in yt)textp(sprintf(if(zero)'%.1f' else '%.2f',v),233.6,dy(v,r,c(lo,hi)),5,just='right')
 textp('Metric value',220,240,6,rot=90);for(i in 1:7)textp(labels[i],dx(i,r,c(.5,7.5)),306,5.36,just='right',rot=35)
 rectp(c(258,167.5,266,175),'#4C78A8',NA);textp('Development OOF',269,171.2,5,just='left');rectp(c(324,167.5,332,175),'#D96C5F',NA);textp('Internal validation',335,171.2,5,just='left')
}
figure5<-function(){
 tag('A',3.04,5);tag('B',176.98,7)
 r<-c(23.16,13.255,155.523,145.618);panel(r);linesd(c(0,1),c(0,1),grey,.5,'64');for(sp in c('development_oof','validation')){z<-cal[cal$split==sp,];cc<-if(sp=='validation')'#D55E00' else '#0072B2';linesd(z$mean_predicted,z$observed,cc,1);pointsd(z$mean_predicted,z$observed,cc,if(sp=='validation')4.3 else 3.1,if(sp=='validation')17 else 16)};popViewport()
 axisplot(r,xlabel='Mean predicted probability of Brucellosis',ylabel='Observed Brucellosis proportion',size=5,labsize=6,xlabgap=13,ylabgap=16)
 legendline(95,127,'Internal validation','#D55E00',4.9,pch=17);legendline(95,137,'Development OOF','#0072B2',4.9,pch=16)
 z<-dca[dca$scenario=='observed_validation_sample'&dca$threshold<=.8+1e-12,];r<-c(195.827,13.255,364.247,145.618);yr<-c(min(-.1,floor(min(z$lower)*10)/10),max(.4,ceiling(max(z$upper)*10)/10));panel(r,c(0,.8),yr)
 grid.polygon(c(z$threshold,rev(z$threshold)),c(z$lower,rev(z$upper)),default.units='native',gp=gpar(fill='#7FB3D54D',col=NA));linesd(z$threshold,z$model,'#08799A',1);linesd(z$threshold,z$test_all,'#D55E00',1);linesd(c(0,.8),c(0,0),grey,.5,'64');popViewport()
 yt<-seq(yr[1],yr[2],.1);axisplot(r,c(0,.8),yr,seq(0,.8,.1),yt,sprintf('%.1f',seq(0,.8,.1)),sprintf('%.1f',yt),xlabel='Threshold probability',ylabel='Net benefit',size=5,labsize=6,xlabgap=14,ylabgap=17)
 legendline(294,23,paste(M[['algorithm']],'model'),'#08799A',4.9);legendline(294,29.55,'Treat all as Brucellosis','#D55E00',4.9);legendline(294,36.1,'Treat none',grey,4.9,lty='64')
}
python_beeswarm_offsets<-function(shaps,nbins=100L,row_height=.4,seed=2026L){set.seed(seed);n<-length(shaps);si<-sample.int(n,n);sv<-shaps[si];q<-round(nbins*(sv-min(sv))/(max(sv)-min(sv)+1e-8));ord<-order(q+rnorm(n)*1e-6);layer<-0L;last<- -1;ys<-numeric(n);for(j in ord){if(q[j]!=last)layer<-0L;ys[j]<-ceiling(layer/2)*((layer%%2)*2-1);layer<-layer+1L;last<-q[j]};ys<-ys*.9*row_height/max(ys+1);out<-numeric(n);out[si]<-ys;out}
feature_color<-function(v){lo<-quantile(v,.05);hi<-quantile(v,.95);if(lo==hi){lo<-quantile(v,.01);hi<-quantile(v,.99)};if(lo==hi){lo<-min(v);hi<-max(v)};if(lo==hi)return(rep(.5,length(v)));(pmax(lo,pmin(hi,v))-lo)/(hi-lo)}
shap_long<-read('validation_shap_long.csv');shap_long$analysis_row_id<-shap_long$patient_id;stopifnot(nrow(shap_long)==nrow(test)*chosen$k,setequal(unique(shap_long$feature),selected_features),setequal(unique(shap_long$patient_id),test$patient_id),!anyDuplicated(paste(shap_long$patient_id,shap_long$feature)));shap_sum<-tapply(shap_long$shap_value,shap_long$patient_id,sum);shap_base<-tapply(shap_long$base_value,shap_long$patient_id,function(x){stopifnot(length(unique(x))==1L);x[1]});reconstruction<-if(meta[['shap_scale']]=='log_odds')plogis(shap_sum+shap_base) else shap_sum+shap_base;near(reconstruction,test$probability[match(names(shap_sum),test$patient_id)],tol=1e-5);shap_rank<-sort(tapply(abs(shap_long$shap_value),shap_long$feature,mean),decreasing=TRUE)
shap_plot<-do.call(rbind,lapply(seq_along(shap_rank),function(i){f<-names(shap_rank)[i];z<-shap_long[shap_long$feature==f,];z$rank<-i;z$display_y<-length(shap_rank)-i+1+python_beeswarm_offsets(z$shap_value);z$display_color<-feature_color(z$feature_value);z}))
stopifnot(identical(shap_plot$shap_value,shap_long$shap_value[match(paste(shap_plot$analysis_row_id,shap_plot$feature),paste(shap_long$analysis_row_id,shap_long$feature))]))
write.csv(shap_plot,file.path(output,'shap_render_coordinates.csv'),row.names=FALSE,na='')
figure6<-function(){
 n<-length(shap_rank);r<-c(30.7,7,215,194);xr<-range(shap_plot$shap_value);xr<-xr+c(-1,1)*max(diff(xr)*.035,.001);yr<-c(.48,n+.52);panel(r,xr,yr)
 for(i in 1:n)linesd(xr,c(i,i),'#CCCCCC',.3,'13');linesd(c(0,0),yr,'#999999',.38)
 pal<-colorRampPalette(c('#008BFB','#A65AA9','#FF0051'))(1001);cc<-pal[round(shap_plot$display_color*1000)+1];pointsd(shap_plot$shap_value,shap_plot$display_y,cc,1.25,16);popViewport()
 for(i in seq_along(shap_rank))textp(featurelabel(names(shap_rank)[i]),28.7,dy(n-i+1,r,yr),min(6,178/n),just='right',col='black')
 linep(r[c(1,3)],rep(r[4],2),'black',.42);xt<-pretty(xr,4);xt<-xt[xt>=xr[1]&xt<=xr[2]];for(v in xt){x<-dx(v,r,xr);linep(c(x,x),c(194,195.5),'black',.32);textp(format(v,trim=TRUE,digits=3),x,198,3.76,col='black')}
 textp('SHAP value (impact on model output)',123.2,204,4.4,col='black')
 for(i in 1:256){y0<-84+(256-i)/256*39;rectp(c(223,y0,226.5,y0+39/256+.05),pal[round((i-1)/255*1000)+1],NA)}
 textp('Feature value',229,80.5,3.68,col='black');textp('High',228,84.5,3.6,col='black',just='left');textp('Low',228,123,3.6,col='black',just='left')
}
if(Sys.getenv('BVI_SKIP_MAIN',unset='0')!='1'){
 savefig('Figure1',537.12,264.96,figure1)
 savefig('Figure2',418.814,194.663,function()figure2(TRUE))
 savefig('Figure3',342.787,301.395,figure3)
 savefig('Figure4',408.211,339.13,function()figure4(TRUE))
 savefig('Figure5',369.592,163.323,figure5)
 savefig('Figure6',249.425,210.345,figure6)
 capture.output(sessionInfo(),file=file.path(output,'R_sessionInfo.txt'));write.csv(data.frame(check=c('probability_auc_ap_confusion_recomputed','greedy_51_steps_mean_sd_se_recomputed',paste0('standard_one_se_minimum_k',chosen$k),'ten_model_pooled_oof_auc_recomputed','candidate_shap_full51_recomputed','validation_shap_reconstruction','roc_threshold_vertices','ap_preserving_steps','zero_baseline_metric_bars','calibration_bin_totals_and_means','dca_coordinates_recomputed_from_exact_locked_scores'),passed=TRUE),file.path(output,'R_plot_numeric_QA.csv'),row.names=FALSE)
 writeLines(c('Renderer: R grid and Cairo','No fitted models created or changed by plotting','Original PDF dimensions and panel positions retained','No additional titles, subtitles, watermarks or in-figure QA notes','ROC line segments preserve tied-score area','AP-compatible PR steps','All SHAP x values unchanged; vertical stack and display-only colors calculated in R',paste('Font:',FONT)),file.path(output,'R_figure_QA_notes.txt'))
}
