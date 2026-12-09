% Step 2: Systematic Selection of Semi-Active Combinations under Physical Constraints
% Uses select_pure_z_xy_compensators_v5 across (KZ, KXY) pairs with all aspheres locked.
clear; clc;
addpath('D:\work\LensModel_248');

T = readtable('D:\work\LensModel_248\sensitivity_matrix.csv', 'VariableNamingRule', 'preserve');
num_zernike = 25;
idx_z1 = 1:num_zernike:height(T);
x_f = double(T.FieldX(idx_z1));
y_f = double(T.FieldY(idx_z1));
S   = double(T{:, 8:end});

fp_data = load('D:\work\LensModel_248\mc_nominal_fp.mat');
z_nom = double(fp_data.z_nom(:));

base_cfg = struct();
base_cfg.lambda_nm           = 248.338;
base_cfg.NA                  = 0.80;
base_cfg.num_zernike         = num_zernike;
base_cfg.Px = 13; base_cfg.Py = 7; base_cfg.Lx = 26.0; base_cfg.Ly = 6.0;
base_cfg.x_f = x_f; base_cfg.y_f = y_f;

base_cfg.deliver_dist_max_nm = 5.0;
base_cfg.deliver_tfd_nm      = 40.0;
base_cfg.deliver_wfe_max_nm  = 5.0;
base_cfg.target_yield        = 0.95;
base_cfg.exp_scenario        = 'balanced';

base_cfg.mc_mode             = 'correlated';
base_cfg.design_fingerprint  = z_nom;
base_cfg.tol_lens_Z_um       = 0.5;
base_cfg.tol_lens_XY_um      = 0.5;
base_cfg.tol_lens_tilt_urad  = 0.5;
base_cfg.surf_ho_rms_wave    = 0.004;
base_cfg.n_mc                = 250;
base_cfg.n_mc_verify         = 300;
base_cfg.top_final_K         = 4;

% Physical reality constraints (Table 3 248nm NA=0.80)
base_cfg.special_lenses      = [1, 3, 10];   % Lock all 3 aspheres (L1, L3, L10)
base_cfg.air_gaps_mm         = [2.41, 4.98, 27.57, 26.90, 32.33, 0.75, 0.75, 0.75, 0.75, 3.40, ...
                                39.39, 24.44, 40.57, 13.77, 0.75, 0.75, 7.60, 0.75, 37.38, 0.84, ...
                                0.75, 2.59, 8.14, 0.90];
base_cfg.min_Z_gap_mm        = 15.0;
base_cfg.min_XY_gap_mm       = 5.0;
base_cfg.min_cross_gap_mm    = 5.0;
base_cfg.adj_Z_penalty       = 0.10;
base_cfg.stop_after_lens     = 17;
base_cfg.forbid_Z_below_stop = true;
base_cfg.forbid_last_lens    = false;
base_cfg.lens_diameters_mm   = [126.26, 127.74, 122.69, 116.59, 138.29, 168.77, 198.98, 224.19, ...
                                221.24, 198.94, 170.72, 145.88, 136.55, 169.31, 199.44, 241.07, ...
                                258.13, 261.73, 260.74, 263.64, 238.00, 200.32, 173.86, 159.05, 64.35];
base_cfg.max_movable_diam_mm = 260.0;
base_cfg.auto_cfg            = true;
base_cfg.auto_tune           = false;
base_cfg.do_plot             = false;

pairs = [4 3; 4 4; 5 4; 5 5; 6 4; 6 5; 7 5];
combos = struct([]);

for i = 1:size(pairs, 1)
    kz = pairs(i, 1);
    kxy = pairs(i, 2);
    name = sprintf('SA_%dZ_%dXY', kz, kxy);
    fprintf('\n========== Selecting %s ==========\n', name);
    cfg = base_cfg;
    cfg.KZ_sweep = kz;
    cfg.KXY_sweep = kxy;
    res = select_pure_z_xy_compensators_v5(S, cfg);
    combos(i).name = name;
    combos(i).nZ = kz;
    combos(i).nXY = kxy;
    combos(i).n_frames = kz + kxy;
    combos(i).n_dof = kz + 2*kxy + 2; % Z + 2*XY + RS-Z + Lambda
    combos(i).z_lenses = sort(res.best.z_lenses(:))';
    combos(i).xy_lenses = sort(res.best.xy_lenses(:))';
    combos(i).v5_yield = res.best_verify.joint_yield;
    combos(i).v5_score = res.best.J_total;
    combos(i).kappa_z_eq = res.best.kappa_axi_eq;
    combos(i).kappa_xy = res.best.kappa_xy;
    fprintf('RESULT %s: Z=%s | XY=%s | v5_yield=%.1f%%\n', ...
        name, mat2str(combos(i).z_lenses), mat2str(combos(i).xy_lenses), 100*combos(i).v5_yield);
end

out_json = 'D:\work\LensModel_248\iq_comp_framework\selected_semiactive_combos.json';
fid = fopen(out_json, 'w');
fprintf(fid, '%s', jsonencode(combos));
fclose(fid);
save('D:\work\LensModel_248\iq_comp_framework\selected_semiactive_combos.mat', 'combos', 'base_cfg');
fprintf('\nSaved %d combinations -> %s\n', numel(combos), out_json);
