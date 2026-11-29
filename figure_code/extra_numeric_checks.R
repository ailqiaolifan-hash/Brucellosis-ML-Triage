# Strict current-run checks supplement the original R renderer's tests.
# This file is sourced only after the current predictions and metrics are loaded.
stopifnot(nrow(oof)==as.integer(meta[['development_n']]),
          nrow(test)==as.integer(meta[['validation_n']]),
          nrow(oof)+nrow(test)==1522L)
near(val$threshold,as.numeric(meta[['threshold']]))
near(dev$threshold,val$threshold)
folds<-read('algorithm_fold_metrics.csv')
stopifnot(nrow(folds)==50L,setequal(folds$algorithm,rank$algorithm))
for(algo in rank$algorithm){
 z<-folds[folds$algorithm==algo,]; rr<-rank[rank$algorithm==algo,]
 stopifnot(setequal(z$outer_fold,1:5),nrow(z)==5L)
 near(mean(z$roc_auc),rr$mean_cv_roc_auc)
 near(sd(z$roc_auc),rr$sd_cv_roc_auc)
 near(sd(z$roc_auc)/sqrt(5),rr$se_cv_roc_auc)
 z<-ten[ten$algorithm==algo,]
 stopifnot(!anyDuplicated(z$patient_id),
           identical(as.integer(z$y),as.integer(oof$y[match(z$patient_id,oof$patient_id)])))
}
metric_keys<-c('roc_auc','pr_auc','accuracy','sensitivity','specificity','ppv','npv','f1','balanced_accuracy','brier')
bootstrap_checks<-list()
for(sp in c('development_oof','validation')){
 bt<-read(paste0('bootstrap_',sp,'.csv')); mm<-predmetrics[predmetrics$split==sp,]
 stopifnot(nrow(bt)==as.integer(meta[['bootstrap_replicates']]))
 for(k in metric_keys){
  values<-bt[[k]];values<-values[is.finite(values)]
  stopifnot(length(values)>0)
  ci<-quantile(values,c(.025,.975),names=FALSE,type=7)
  near(ci,as.numeric(mm[c(paste0(k,'_lo'),paste0(k,'_hi'))]))
  near(length(values),mm[[paste0(k,'_bootstrap_valid')]])
 }
 bootstrap_checks[[sp]]<-nrow(bt)
 pp<-if(sp=='validation')test else oof
 near(mean((pp$y-pp$probability)^2),mm$brier)
 bins<-unique(as.numeric(quantile(pp$probability,seq(0,1,.1),type=7)))
 b<-if(length(bins)<2)rep(0,nrow(pp)) else as.integer(cut(pp$probability,bins,include.lowest=TRUE,right=TRUE))-1L
 zz<-cal[cal$split==sp,]
 for(i in seq_len(nrow(zz))){
  ii<-b==zz$bin[i];near(sum(ii),zz$n[i])
  # Existing XGBoost validation-bin means used float32 accumulation. Exact
  # stored scores are read as doubles by R; preserve source values and allow
  # one float32 precision unit only for this mean comparison.
  near(mean(pp$probability[ii]),zz$mean_predicted[i],tol=1e-7)
  near(mean(pp$y[ii]),zz$observed[i])
 }
 cs<-read('calibration_summary.csv');cc<-cs[cs$split==sp,]
 near(sum(zz$n*abs(zz$mean_predicted-zz$observed))/nrow(pp),cc$ece)
 near(mm$brier,cc$brier)
}
write.csv(data.frame(check=c('outer_fold_mean_sd_se','all_benchmark_ids_and_labels','bootstrap_percentile_intervals','current_counts_and_threshold','quantile_calibration_bins','ece_and_brier'),passed=TRUE),file.path(output,'R_additional_numeric_QA.csv'),row.names=FALSE)
