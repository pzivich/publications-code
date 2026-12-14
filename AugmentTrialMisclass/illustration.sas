/**********************************************************************************************************
* Randomized Trials Augmented by Observational Data with Misclassified Outcomes
* 	- Recreate the illustrative ACTG example
* 
* Stephen Cole (with some formatting edits by Paul Zivich)
**********************************************************************************************************/

/* Setup Environment */
options pagesize = 60 linesize = 80 nodate pageno = 1;
dm "log; clear; out; clear;";
%LET dir = publications-code\AugmentTrialMisclass;  /*TODO: update your filepath*/
ods listing gpath = "&dir.\" image_dpi = 600;

* ACTG 320 data;
proc import datafile="&dir\exdata.csv"
    out=all
    dbms=csv
    replace;
    getnames=yes;
    guessingrows=max;
run;


* Estimator (expressed using estimating equations);
proc iml;
	title2 "Fuse";
	use all;
		read all var {r} into r;
		read all var {male} into w;
		read all var {art} into a;
		read all var {delta} into v;
		read all var {y} into y;
	close all;
	n = nrow(y);
	q = 24;
	missv = loc(v = .); * find missing V and replace with 0s;
	v[missv] = 0;
	start f(beta) global(n, r, w, a, v, y, osw);
		pi = 1 / (1 + exp(-(beta[1] + beta[2] * w))); * sampling nusiance model;
		f1 = (r - pi);
		f2 = (r - pi) # w;
		osw = r + (1 - r) # pi / (1 - pi); * odds sampling weights, targeting R = 1;
		f3 = r # v # (y - beta[3]); * Sens;
		f4 = r # (1 - v) # ((1 - y) - beta[4]); * Spec;
		mu = 1 / (1 + exp(-(beta[5] + beta[6] * a + beta[7] * w + beta[8] * (a # w)))); * outcome nusiance model;
		mu0 = 1 / (1 + exp(-(beta[5] + beta[6] * 0 + beta[7] * w + beta[8] * (0 # w))));
		f5 = (y - mu);
		f6 = (y - mu) # a;
		f7 = (y - mu) # w;
		f8 = (y - mu) # a # w;
		mu2 = 1 / (1 + exp(-(beta[9] + beta[10] * a + beta[11] * w + beta[12] * (a # w)))); * IOSW outcome nusiance model;
		mu20 = 1 / (1 + exp(-(beta[9] + beta[10] * 0 + beta[11] * w + beta[12] * (0 # w))));
		f9 = (y - mu2) # osw;
		f10 = (y - mu2) # a # osw;
		f11 = (y - mu2) # w # osw;
		f12 = (y - mu2) # a # w # osw;
		f13 = r # a # (v - beta[13]); * trial treated risk;
		f14 = r # (1 - a) # (v - beta[14]); * trial untreated risk;
		f15 = (1 - r) # (y - beta[15]); * obs untreated risk;
		f16 = (1 - a) # (y - beta[16]) # osw; * weighted obs untreated risk;
		f17 = j(n, 1, beta[17] # (beta[3] + beta[4] - 1) - (beta[16] + beta[4] - 1) ); * weighted RG obs untreated risk;
		f18 = r # (mu0 - beta[18]); * gcomp untreated risk;
		f19 = j(n, 1, beta[19] # (beta[3] + beta[4] - 1) - (beta[18] + beta[4] - 1) ); * gcomp RG untreated risk;
		f20 = r # (mu20 - beta[20]); * Reg AIPW;
		f21 = j(n, 1, beta[21] # (beta[3] + beta[4] - 1) - (beta[20] + beta[4] - 1) ); * RG reg AIPW untreated risk;
		f22 = j(n, 1, (beta[13] - beta[14]) - beta[22]); * Trial RD;
		f23 = j(n, 1, (beta[13] - beta[20]) - beta[23]); * Standardized but not corrected fused RD;
		f24 = j(n, 1, (beta[13] - beta[21]) - beta[24]); * Fused RD;
		f = f1 || f2 || f3 || f4 || f5 || f6 || f7 || f8 || f9 || f10 || f11 || f12 || f13 || f14 ||
			f15 || f16 || f17 || f18 || f19 || f20 || f21 || f22 || f23 || f24;
		return(f);
	finish f;
	start ee(beta);				
		ef = f(beta);
		return(ef[+,]);       								
	finish ee;                       								
	initial = j(q, 1, .1);
	optn = q || 0;
	tc = j(1, 12, .);
	tc[1:2] = 999; tc[3:12] = 1e-12;
	call nlplm(rc, betahat, "ee", initial, optn, , tc);
	par = q||.||.;
	call nlpfdd(func, deriv, na, "ee", betahat, par);
	bread = - (deriv) / n;
	residuals = f(betahat);
	outerprod = residuals` * residuals;
	filling = outerprod / n;
	sandwich = ( inv(bread) * filling * inv(bread)` ) / n;
	*variable = (1:15)`;
	variable = {"pi-int","pi-w","sens","spec","mu-int","mu-a","mu-w","mu-aw",
		"mu2-int","mu2-a","mu2-w","mu2-aw","trial risk a=1","trial risk a=0",
		"obs risk a=0","weight obs risk a=0","RG above","gcomp a=0","RG above","aipw a=0","RG above","Trial RD","Midway","Fused RD"};
	est = betahat`;
	se = sqrt(vecdiag(sandwich));
	lcl = est - 1.96*se;
	ucl = est + 1.96*se;
	pvalue = 1 - cdf("chisquare", ((est - 0) / se) ## 2, 1);
	print variable est [format = 10.4] se [format = 10.4] lcl [format = 10.4] ucl [format = 10.4] pvalue [format = 10.4];
	meanweight = mean(osw);
	print meanweight;
quit;
run;
