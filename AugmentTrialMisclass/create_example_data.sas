/**********************************************************************************************************
* Randomized Trials Augmented by Observational Data with Misclassified Outcomes
* 	- Creates the illustrative ACTG 320 data set for the fusion
* 
* Stephen Cole (with some formatting edits by Paul Zivich)
**********************************************************************************************************/

/* Setup Environment */
options pagesize = 60 linesize = 80 nodate pageno = 1;
dm "log; clear; out; clear;";
%LET dir = \publications-code\AugmentTrialMisclass; /*TODO: update your filepath*/
ods listing gpath = "&dir.\" image_dpi = 600;

/*Reading in the ACTG 320 source data*/
data a;
	infile "&dir\actg320.23nov16.dat"; 
	input id 1-6 male 8 black 10 hispanic 12 idu 14 art 16 delta 18 drop 20 r 22 age 24-25
		karnof 27-29 days 31-33 cd4 35-37 stop 39-41;
	keep id male art delta age cd4;
proc sort data = a;
	by art;
proc means data = a fw = 5 maxdec = 3;
	var male age cd4 art delta;
	title1 "Corrupted Augmented Trial";
	title2 "ACTG 320";
proc means data = a fw = 5 maxdec = 3;
	by art;
	var male age cd4 art delta;
proc freq data = a;
	tables art * delta / nocol nopercent;
proc genmod data = a desc;
	model delta = art / link = id dist = b;
	ods select modelinfo parameterestimates;
proc genmod data = a desc;
	model delta = art male art * male / link = id dist = b;
	ods select modelinfo parameterestimates;
	title3 "Sex 'modifies' RD";
proc sort data = a; by male;
proc means data = a;
	where art = 0;
	by male;
	var delta;
	title3 "Risks in untreated by sex";
run;

/*Creating unbalanced randomization*/
	* By taking 1/4 of art = 0 group;
data a0; set a; if art = 0;
proc sort data = a0; by delta;
proc surveyselect data = a0 out = b0(rename = (replicate = j)) seed = 127 
	method = srs rep = 1 noprint sampsize = (131 16); *(172 21); 
	strata art delta;
data a1; set a; if art = 1;
data b2; set a1 b0;
	drop j selectionprob samplingweight;
proc means data = b2 fw = 5 maxdec = 3;
	var male age cd4 art delta;
	title2 "ACTG 320, 1/4 of ART=0 group";
proc means data = b2 fw = 5 maxdec = 3;
	where art = 0;
	var male age cd4 art delta;
proc freq data = b2;
	tables art * delta / nocol nopercent;
proc genmod data = b2 desc;
	model delta = art / link = id dist = b;
	ods select modelinfo parameterestimates;run;

/*Creating observational data*/
	* 50% male, with risks of 0.1134 for men and 0.0851 for women;
data obs;
	input male art delta n;
	cards;
0 0 0 2745
0 0 1 255
1 0 0 665
1 0 1 85
;
data obs;
	set obs;
	retain r 0;
	call streaminit(7);
	do i = 1 to n;
		age = round(rand("uniform") * 47 + 18, 1);
		cd4 = round(56.322 * rand("gamma", 1.545), 1);
		output;
	end;
	drop n i;
proc means data = obs;
	title2 "Constructed observational data";
proc freq data = obs;
	tables male * delta / nocol nopercent;
run;

/*Stacking Trial and External Controls into a single data set*/
data all;
	set b2 (in = inb2) obs;
	call streaminit(40);
	if inb2 then r = 1;
	if delta = 1 then y = rand("bernoulli", .95); * Sensitivity;
		else y = rand("bernoulli", .1);           * 1 - Specificity;
	if r = 0 then delta = .;                      * Hide validated outcome in obs data;
proc means;run;

proc export data=all
    outfile="&dir\exdata.csv"
    dbms=csv
    replace;
run;

/*Checking the sampling models here for completeness*/
proc logistic data = all desc;
	model r = male;
	output out = check p = pi;
data check;
	set check;
	osw = r + (1 - r) * pi / (1 - pi);
proc means data = check;
	var pi osw;
proc means data = check;
	where r = 0;
	var pi osw;
proc sort data = check;
	by male;
proc means data = check;
	where r = 0;
	by male;
	var pi osw;
proc means data = check;
	weight osw;
	var male;
run;
