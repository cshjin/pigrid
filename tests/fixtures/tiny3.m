function mpc = tiny3
% Hand-made 3-bus case exercising the MATPOWER converter: non-contiguous bus
% ids, a tap-changing transformer, a bus shunt, an out-of-service branch, a
% synchronous condenser and quadratic generator costs.
mpc.version = '2';
mpc.baseMVA = 100.0;

%% bus data
%	bus_i	type	Pd	Qd	Gs	Bs	area	Vm	Va	baseKV	zone	Vmax	Vmin
mpc.bus = [
	30	 1	 90.0	 30.0	 0.0	 5.0	 1	 1.0	 0.0	 1.0	 1	 1.06	 0.94;
	10	 3	 0.0	 0.0	 0.0	 0.0	 1	 1.0	 0.0	 1.0	 1	 1.06	 0.94;
	20	 2	 20.0	 5.0	 0.0	 0.0	 1	 1.0	 0.0	 1.0	 1	 1.06	 0.94;
];

%% generator data
%	bus	Pg	Qg	Qmax	Qmin	Vg	mBase	status	Pmax	Pmin
mpc.gen = [
	20	 50.0	 0.0	 60.0	 -30.0	 1.0	 100.0	 1	 100.0	 0.0; % GEN
	10	 80.0	 0.0	 120.0	 -60.0	 1.0	 100.0	 1	 200.0	 0.0; % slack
	30	 0.0	 0.0	 30.0	 -20.0	 1.0	 100.0	 1	 0.0	 0.0; % SYNC
	20	 10.0	 0.0	 10.0	 -10.0	 1.0	 100.0	 0	 50.0	 0.0; % offline
];

%% generator cost data
mpc.gencost = [
	2	 0.0	 0.0	 3	   0.010000	   20.000000	   0.000000;
	2	 0.0	 0.0	 3	   0.000000	   14.000000	   0.000000;
	2	 0.0	 0.0	 3	   0.000000	   0.000000	   0.000000;
	2	 0.0	 0.0	 3	   0.000000	   99.000000	   0.000000;
];

%% branch data
%	fbus	tbus	r	x	b	rateA	rateB	rateC	ratio	angle	status	angmin	angmax
mpc.branch = [
	10	 20	 0.010	 0.100	 0.020	 150.0	 150.0	 150.0	 0.0	 0.0	 1	 -30.0	 30.0;
	20	 30	 0.020	 0.150	 0.030	 120.0	 120.0	 120.0	 0.0	 0.0	 1	 -30.0	 30.0;
	10	 30	 0.000	 0.080	 0.000	 0.0	 0.0	 0.0	 0.98	 0.0	 1	 -30.0	 30.0;
	10	 30	 0.050	 0.300	 0.000	 100.0	 100.0	 100.0	 0.0	 0.0	 0	 -30.0	 30.0;
];
