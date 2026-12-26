pub const OBSERVATIONS: &str = "observation_id,x_um,value\n\
    o-0,0,1.00\n\
    o-1,1,1.48\n\
    o-2,2,1.84\n\
    o-3,3,2.00\n\
    o-4,4,1.91\n\
    o-5,5,1.60\n\
    o-6,6,1.14\n\
    o-7,7,0.65\n";

pub const COORDINATES: &str = "prediction_id,x_um\n\
    p-1,0.5\n\
    p-2,3.5\n\
    p-3,6.5\n";

pub const PRIORS: &str = "--mean-prior-mean 0 --mean-prior-sd 5 --amplitude-prior-sd 2 \
    --length-scale-prior-sd-um 5 --noise-prior-sd 0.5 --jitter 0.000001 --timeout-seconds 180";

pub const EXACT_SAMPLER: &str =
    "--chains 2 --tune 2000 --draws 2000 --target-accept 0.99 --seed 20260827";
