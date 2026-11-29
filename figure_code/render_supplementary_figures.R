#!/usr/bin/env Rscript
# Supplementary R figures, matched to the main publication palette.
Sys.setenv(BVI_SKIP_MAIN='1')
sf0<-grep('^--file=',commandArgs(FALSE),value=TRUE)[1]
dir0<-dirname(normalizePath(sub('^--file=','',sf0)))
source(file.path(dir0,'render_main_figures.R'))
has<-function(n)file.exists(file.path(input,n))
forest<-function(r,estimate,lower,upper,labels=NULL,color='#4C78A8',xlabel='',lim=c(0,1),size=7){
 n<-length(estimate);panel(r,lim,c(.5,n+.5))
 for(i in seq_len(n)){j<-n-i+1;if(is.finite(estimate[i])){if(all(is.finite(c(lower[i],upper[i]))))linesd(c(lower[i],upper[i]),c(j,j),color,1);pointsd(estimate[i],j,color,4,16)}}
 popViewport();rectp(r,col=ink,lwd=.5);xt<-seq(lim[1],lim[2],length.out=6)
 for(v in xt){x<-dx(v,r,lim);linep(c(x,x),c(r[4],r[4]+2),ink,.4);textp(sprintf('%.1f',v),x,r[4]+7,6)}
 textp(xlabel,mean(r[c(1,3)]),r[4]+19,7)
 if(!is.null(labels))for(i in seq_len(n))textp(labels[i],r[1]-5,dy(n-i+1,r,c(.5,n+.5)),size,just='right')
}
if(has('missingness_before_imputation.csv')){
 missing<-read('missingness_before_imputation.csv');if(!'split'%in%names(missing))missing$split<-missing$partition;missing$group[missing$group=='B']<-'case';missing$group[missing$group=='F']<-'fever';missing$group[missing$group=='J']<-'arthritis';z<-missing[missing$split=='all'&missing$group%in%c('case','fever','arthritis'),];fs<-unique(z$feature);groups<-c('case','fever','arthritis');mat<-matrix(NA_real_,length(fs),3,dimnames=list(fs,groups));for(i in seq_len(nrow(z)))mat[z$feature[i],z$group[i]]<-z$missing_fraction[i]
 if(!anyNA(mat))savefig('FigureS1_missingness',360,530,function(){
  r<-c(92,25,304,496);n<-length(fs);mx<-max(mat);pal<-colorRampPalette(c('#FFFFFF','#1F4E79'))(1001)
  for(i in seq_len(n))for(j in 1:3){x0<-r[1]+(j-1)*(r[3]-r[1])/3;y0<-r[2]+(i-1)*(r[4]-r[2])/n;v<-mat[i,j];rectp(c(x0,y0,x0+(r[3]-r[1])/3,y0+(r[4]-r[2])/n),pal[1+round(v/max(mx,1e-10)*1000)],'#E7EBEF',.2);textp(sprintf('%.1f',100*v),x0+(r[3]-r[1])/6,y0+(r[4]-r[2])/n/2,5.7,if(v>mx*.6)'white' else ink)}
  for(i in seq_len(n))textp(featurelabel(fs[i]),87,r[2]+(i-.5)*(r[4]-r[2])/n,6.5,just='right')
  for(j in 1:3)textp(c('Brucellosis','Fever','Arthritis')[j],r[1]+(j-.5)*(r[3]-r[1])/3,16,7)
  for(i in 1:100)rectp(c(316,496-i*1.5,324,496-(i-1)*1.5+.05),pal[i*10+1],NA)
  textp(sprintf('%.0f%%',mx*100),329,346,6,just='left');textp('0%',329,496,6,just='left');textp('Missing values (%)',199,515,8)
 })
}
base_labels<-c(primary_selected=paste0(M[['algorithm']],' Greedy',chosen$k),age_sex='Age + sex',selected_lab_only='Selected labs',selected_no_sex='Without sex',selected_no_age='Without age',all51='All 51 features',all_labs_no_demographics='All lab features')
base_col<-c(primary_selected='#D96C5F',age_sex='#9C89B8',selected_lab_only='#2A9D8F',selected_no_sex='#E9C46A',selected_no_age='#A18A6D',all51='#4C78A8',all_labs_no_demographics='#729AA2')
if(has('baseline_metrics.csv')&&has('baseline_validation_predictions.csv')){
 bp<-read('baseline_validation_predictions.csv')
 # Explicitly combine the primary reference and new baseline records without
 # changing a baseline's threshold or score vector.
 bm<-read('baseline_metrics.csv');for(n in intersect(names(base_labels),bm$model))validate_pred(bp[bp$model==n,],bm[bm$model==n,])
 keep<-intersect(names(base_labels),c('primary_selected',bm$model))
 display_bm<-do.call(rbind,lapply(keep,function(n){m<-if(n=='primary_selected')val else bm[bm$model==n,];m[,c('model','roc_auc','roc_auc_lo','roc_auc_hi'),drop=FALSE]}))
 br<-do.call(rbind,lapply(keep,function(n){z<-if(n=='primary_selected')test else bp[bp$model==n,];stopifnot(nrow(z)==nrow(test));near(roc_area(z$y,z$probability),display_bm$roc_auc[display_bm$model==n]);cbind(model=n,coords(z$y,z$probability))}))
 bm<-display_bm
 savefig('FigureS2_baselines',540,235,function(){tag('A',8,8);tag('B',278,8);r<-c(35,24,235,194);panel(r);linesd(c(0,1),c(0,1),grey,.5,'64');for(n in bm$model){d<-br[br$model==n,];linesd(d$x,d$y,base_col[[n]],1)};popViewport();axisplot(r,xlabel='False positive rate (1 - specificity)',ylabel='Sensitivity',size=6,labsize=7,xlabgap=19,ylabgap=22)
  for(i in seq_len(nrow(bm)))legendline(125,186-(nrow(bm)-i)*8,base_labels[[bm$model[i]]],base_col[[bm$model[i]]],5.3)
  forest(c(395,24,520,194),bm$roc_auc,bm$roc_auc_lo,bm$roc_auc_hi,unname(base_labels[bm$model]),xlabel='ROC-AUC',lim=c(.5,1),size=7)
 })
}
if(has('subgroup_metrics.csv')){
 sg<-read(if(has('subgroup_reporting.csv'))'subgroup_reporting.csv' else 'subgroup_metrics.csv');sg<-sg[sg$n>0,];for(k in c('roc_auc','pr_auc')){sg[[paste0(k,'_lo')]][pmin(sg$cases,sg$controls)<5]<-NA_real_;sg[[paste0(k,'_hi')]][pmin(sg$cases,sg$controls)<5]<-NA_real_};for(k in c('sensitivity','specificity')){small<-if(k=='sensitivity')sg$cases<5 else sg$controls<5;sg[[paste0(k,'_lo')]][small]<-NA_real_;sg[[paste0(k,'_hi')]][small]<-NA_real_};labels<-sg$group
 labels[labels=='male']<-'Male';labels[labels=='female']<-'Female';labels[labels%in%c('case_vs_fever','B_vs_F')]<-'Cases vs fever';labels[labels%in%c('case_vs_arthritis','B_vs_J')]<-'Cases vs arthritis';labels[sg$stratum=='age']<-paste('Age',labels[sg$stratum=='age'])
 savefig('FigureS3_subgroups',600,300,function(){for(i in 1:3){k<-c('roc_auc','sensitivity','specificity')[i];lab<-c('ROC-AUC','Sensitivity','Specificity')[i];tag(LETTERS[i],110+(i-1)*163,9);forest(c(116+(i-1)*162,28,255+(i-1)*162,266),sg[[k]],sg[[paste0(k,'_lo')]],sg[[paste0(k,'_hi')]],if(i==1)labels else NULL,xlabel=lab,color=c('#4C78A8','#2A9D8F','#9C89B8')[i],size=7)}})
}
if(has('prevalence_scenarios.csv')){
 ps<-read('prevalence_scenarios.csv');near(ps$ppv,val$sensitivity*ps$prevalence/(val$sensitivity*ps$prevalence+(1-val$specificity)*(1-ps$prevalence)));near(ps$npv,val$specificity*(1-ps$prevalence)/((1-val$sensitivity)*ps$prevalence+val$specificity*(1-ps$prevalence)))
 savefig('FigureS4_prevalence',450,205,function(){for(i in 1:2){r<-c(37+(i-1)*225,23,211+(i-1)*225,167);k<-c('ppv','npv')[i];tag(LETTERS[i],8+(i-1)*225,8);panel(r,c(0,max(ps$prevalence)),c(0,1));linesd(ps$prevalence,ps[[k]],c('#D96C5F','#4C78A8')[i],1);pointsd(ps$prevalence,ps[[k]],c('#D96C5F','#4C78A8')[i],3,16);popViewport();xt<-c(0,.05,.1,.15,.2);axisplot(r,c(0,.2),c(0,1),xt,seq(0,1,.2),paste0(round(xt*100),'%'),sprintf('%.1f',seq(0,1,.2)),xlabel='Assumed prevalence',ylabel=c('Positive predictive value','Negative predictive value')[i],size=6,labsize=7,xlabgap=20,ylabgap=23)}})
}
if(has('dca_coordinates.csv')){
 dt<-dca[dca$scenario=='assumed_target_prevalence_prior_shift'&dca$threshold>=.01-1e-9&dca$threshold<=.05+1e-9,];pis<-sort(unique(dt$target_prevalence))
 if(length(pis))savefig('FigureS5_target_dca_low_thresholds',540,365,function(){
  for(i in seq_along(pis)){j<-(i-1)%%3;k<-(i-1)%/%3;r<-c(38+j*180,28+k*178,166+j*180,154+k*178);z<-dt[abs(dt$target_prevalence-pis[i])<1e-12,];yr<-range(c(z$lower,z$upper,z$test_all,0));dyv<-diff(yr);yr<-yr+c(-1,1)*max(.02*dyv,.0002);panel(r,c(.01,.05),yr);grid.polygon(c(z$threshold,rev(z$threshold)),c(z$lower,rev(z$upper)),default.units='native',gp=gpar(fill='#7FB3D54D',col=NA));linesd(z$threshold,z$model,'#08799A',1);linesd(z$threshold,z$test_all,'#D55E00',1);linesd(c(.01,.05),c(0,0),grey,.5,'64');popViewport();yt<-pretty(yr,4);yt<-yt[yt>=yr[1]&yt<=yr[2]];axisplot(r,c(.01,.05),yr,seq(.01,.05,.01),yt,paste0(1:5,'%'),format(yt,trim=TRUE,digits=2),xlabel='Threshold probability',ylabel='Net benefit',title='',size=5.5,labsize=6.5,xlabgap=18,ylabgap=25);tag(LETTERS[i],6+j*180,9+k*178);textp(paste0('Prevalence ',pis[i]*100,'%'),r[1]+5,r[4]-10,5.2,just='left')}
  legendline(392,245,paste(M[['algorithm']],'model'),'#08799A',7);legendline(392,264,'Treat all as Brucellosis','#D55E00',7);legendline(392,283,'Treat none',grey,7,'64')
 })
}
if(has('complete_case_metrics.csv')){
 cm<-read('complete_case_metrics.csv');cm<-cm[is.finite(cm$roc_auc),]
 key<-if('analysis'%in%names(cm))'analysis' else 'model';cpred<-read('complete_case_predictions.csv');for(n in cm[[key]])validate_pred(cpred[cpred$model==n,],cm[cm[[key]]==n,])
 cl<-c(same_locked_model_complete_subset='Locked primary',locked_model_complete_test='Locked primary',locked_primary_on_complete_validation='Locked primary',complete_case_retrained_fixed_feature_list='Complete-case refit',locked_model_on_complete_cases='Locked primary',complete_case_retrain='Complete-case refit',locked_model_complete_cases='Locked primary',locked_primary_complete_case='Locked primary',complete_case_retrained='Complete-case refit')
 # The all-validation primary row is shown in Figure4, not duplicated as a
 # complete-case analysis. Keep only source rows labeled as complete cases.
 cm<-cm[!cm[[key]]%in%c('locked_model_all_test','wide92','primary_all_validation'),]
 labs<-unname(cl[cm[[key]]]);labs[is.na(labs)]<-cm[[key]][is.na(labs)]
 if(nrow(cm))savefig('FigureS6_complete_cases',590,175,function(){for(i in 1:3){kk<-c('roc_auc','pr_auc','sensitivity')[i];lab<-c('ROC-AUC','AP','Sensitivity')[i];tag(LETTERS[i],120+(i-1)*155,10);forest(c(125+(i-1)*155,35,265+(i-1)*155,130),cm[[kk]],cm[[paste0(kk,'_lo')]],cm[[paste0(kk,'_hi')]],if(i==1)labs else NULL,xlabel=lab,size=7,color=c('#4C78A8','#2A9D8F','#9C89B8')[i])}})
}
if(has('feature_correlations_spearman.csv')){
 cq<-read('feature_correlations_spearman.csv');cp<-do.call(rbind,lapply(seq_len(nrow(cq)),function(i)data.frame(feature1=cq$feature[i],feature2=names(cq)[-1],rho=as.numeric(cq[i,-1]))));fs<-unique(cp$feature1);n<-length(fs);mat<-matrix(NA_real_,n,n,dimnames=list(fs,fs));for(i in seq_len(nrow(cp)))mat[cp$feature1[i],cp$feature2[i]]<-cp$rho[i];near(as.vector(mat),as.vector(t(mat)));near(diag(mat),rep(1,n)); raw_matrix<-sapply(fs,function(f){q<-shap_long[shap_long$feature==f,];q$feature_value[match(test$patient_id,q$patient_id)]});near(as.vector(mat),as.vector(cor(raw_matrix,method='spearman')))
 savefig('FigureS7_correlation',360,365,function(){r<-c(55,20,305,270);pal<-colorRampPalette(c('#1F4E79','#FFFFFF','#D96C5F'))(1001);for(i in 1:n)for(j in 1:n){v<-mat[i,j];cc<-if(is.finite(v))pal[1+round((v+1)/2*1000)] else '#CCCCCC';x0<-r[1]+(j-1)*(r[3]-r[1])/n;y0<-r[2]+(i-1)*(r[4]-r[2])/n;rectp(c(x0,y0,x0+(r[3]-r[1])/n+.02,y0+(r[4]-r[2])/n+.02),cc,NA)}
  for(i in 1:n){textp(featurelabel(fs[i]),51,r[2]+(i-.5)*(r[4]-r[2])/n,8,just='right');textp(featurelabel(fs[i]),r[1]+(i-.5)*(r[3]-r[1])/n,r[4]+3,8,just='right',rot=90)}
  for(i in 1:256)rectp(c(323,245-i*.7,331,245-(i-1)*.7+.03),pal[1+round((i-1)/255*1000)],NA)
  textp('1',336,66,7,just='left');textp('0',336,155,7,just='left');textp('-1',336,245,7,just='left');textp("Spearman's rho",328,52,6)
 })
}
if(has('ablation_paired_auc.csv')){
 ab<-read('ablation_paired_auc.csv');am<-read('ablation_metrics.csv')
 stopifnot('feature'%in%names(ab))
 stopifnot(nrow(ab)==length(selected_features),setequal(ab$feature,selected_features))
 ab<-ab[match(selected_features,ab$feature),]
 near(ab$auc_difference,val$roc_auc-am$roc_auc[match(ab$feature,am$removed)])
 savefig('FigureS8_ablation',360,250,function(){
  r<-c(100,20,340,215);xr<-c(floor((min(ab$ci_lower)-.003)*100)/100,ceiling((max(ab$ci_upper)+.003)*100)/100);n<-nrow(ab)
  panel(r,xr,c(.5,n+.5));linesd(c(0,0),c(.5,n+.5),grey,.6,'64')
  for(i in seq_len(n)){j<-n-i+1;linesd(c(ab$ci_lower[i],ab$ci_upper[i]),c(j,j),'#4C78A8',1);pointsd(ab$auc_difference[i],j,'#4C78A8',4,16)}
  popViewport();rectp(r,col=ink,lwd=.5)
  xt<-pretty(xr,5);xt<-xt[xt>=xr[1]&xt<=xr[2]]
  for(v in xt){x<-dx(v,r,xr);linep(c(x,x),c(r[4],r[4]+2),ink,.4);textp(sprintf('%.2f',v),x,r[4]+7,6)}
  textp('ROC-AUC difference (full - ablated)',mean(r[c(1,3)]),r[4]+20,7)
  for(i in seq_len(n))textp(paste('Without',featurelabel(ab$feature[i])),r[1]-5,dy(n-i+1,r,c(.5,n+.5)),8,just='right')
 })
}
capture.output(sessionInfo(),file=file.path(output,'R_supplement_sessionInfo.txt'))
