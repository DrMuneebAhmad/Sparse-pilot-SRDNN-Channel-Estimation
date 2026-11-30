function out = srdnn_channel_demo(nFrames, makePlots, outputDir, weightsFile)
% Inspired by M. Ahmad, T. Shakeel, and S. Y. Shin, "Image super resolution
% based channel estimation for future wireless communication," Computer Networks, 2023.
% DOI: 10.1016/j.comnet.2023.110057.
if nargin < 1 || isempty(nFrames), nFrames = 2000; end
if nargin < 2 || isempty(makePlots), makePlots = true; end
validateattributes(nFrames,{'numeric'},{'scalar','integer','>=',2});
root = fileparts(mfilename('fullpath'));
if nargin < 3 || isempty(outputDir), outputDir = fullfile(root, 'results'); end
if ~exist(outputDir, 'dir'), mkdir(outputDir); end
if nargin < 4 || isempty(weightsFile)
    model = srdnn_model;
else
    model = load(weightsFile);
end
c = model.config;
nf = double(c.nf); nt = double(c.nt); nfft = double(c.nfft);
fp = double(c.fp(:)); tp = double(c.tp(:));
delays = double(c.delays(:)); pdp = double(c.pdp(:)); rho = double(c.rho);
snrDb = double(c.snr_db(:)); ns = numel(snrDb); np = numel(fp)*numel(tp);
basis = exp(-2i*pi*(0:nf-1)'*delays'/nfft);
rf = basis*diag(pdp)*basis';
rt = rho.^abs((0:nt-1)'-(0:nt-1));
covariance = kron(rt, rf);
pilotGrid = false(nf, nt); pilotGrid(fp, tp) = true;
pilotIds = find(pilotGrid(:));
rhp = covariance(:, pilotIds); rpp = covariance(pilotIds, pilotIds);
af = interp1(fp, eye(numel(fp)), (1:nf)', 'linear');
at = interp1(tp, eye(numel(tp)), (1:nt)', 'linear');
upsample = kron(at, af);
rng(double(c.test_seed), 'twister');
taps = (randn(numel(delays), nt, nFrames)+1i*randn(numel(delays), nt, nFrames))/sqrt(2);
for t = 2:nt
    taps(:, t, :) = rho*taps(:, t-1, :)+sqrt(1-rho^2)*taps(:, t, :);
end
taps = bsxfun(@times, taps, sqrt(pdp));
h = reshape(basis*reshape(taps, numel(delays), []), nf, nt, nFrames);
unitNoise = (randn(numel(fp), numel(tp), nFrames)+1i*randn(numel(fp), numel(tp), nFrames))/sqrt(2);
energy = mean(abs(reshape(h, nf*nt, nFrames)).^2, 1)';
frameError = zeros(nFrames, ns, 4);
nmse = zeros(ns, 4); nmseSE = zeros(ns, 4); mse = zeros(ns, 4);
theoryMse = zeros(ns, 1);
names = {'Bilinear LS', 'Compact SR only', 'Compact SR + DnN', 'Known-covariance LMMSE'};
for s = 1:ns
    variance = 10^(-snrDb(s)/10);
    z = h(fp, tp, :)+sqrt(variance)*unitNoise;
    % Bilinear expansion supplies a full grid; the learned SR stage refines this grid.
    raw = reshape(upsample*reshape(z, np, nFrames), nf, nt, nFrames);
    wiener = rhp/(rpp+variance*eye(np));
    theoryMse(s) = real(trace(covariance)-trace(wiener*rhp'))/(nf*nt);
    for first = 1:32:nFrames
        last = min(first+31, nFrames); ids = first:last;
        x = raw(:, :, ids);
        % Super-resolution: refine the expanded pilot image with a learned spatial correction.
        sr = super_resolution_stage(model.sr, x);
        % Denoising: correct the SR output using its spatial structure and known pilot SNR.
        cascade = denoising_stage(model.den, sr, snrDb(s));
        oracle = reshape(wiener*reshape(z(:, :, ids), np, []), nf, nt, numel(ids));
        estimates = {x, sr, cascade, oracle};
        for k = 1:4
            diff = estimates{k}-h(:, :, ids);
            frameError(ids, s, k) = reshape(mean(abs(reshape(diff, nf*nt, [])).^2, 1), [], 1);
        end
        if s == 3 && first == 1
            out.example.h = h(:, :, 1);
            out.example.pilots = z(:, :, 1);
            for k = 1:4, out.example.estimates(:, :, k) = estimates{k}(:, :, 1); end
            out.example.snr_db = snrDb(s);
        end
    end
    for k = 1:4
        err = frameError(:, s, k);
        mse(s, k) = mean(err);
        nmse(s, k) = mean(err)/mean(energy);
        nmseSE(s, k) = std(err-nmse(s, k)*energy)/sqrt(nFrames)/mean(energy);
    end
    fprintf('Pilot SNR %2g dB: NMSE [bilinear, SR, SR+DnN, LMMSE] = [%7.3f %7.3f %7.3f %7.3f] dB\n', snrDb(s), 10*log10(nmse(s, :)));
end
out.config = c; out.config.n_test = nFrames;
out.estimator_names = names; out.snr_db = snrDb;
out.nmse = nmse; out.nmse_standard_error = nmseSE;
out.mse = mse; out.frame_error = frameError; out.frame_energy = energy;
out.lmmse_theory_mse = theoryMse;
out.sample_mean_channel_power = mean(energy);
out.pilot_interpolation_error = max(max(abs(upsample(pilotIds, :)-eye(np))));
out.pilot_fraction = np/(nf*nt);
out.noise_variance_convention = 'Complex pilot noise variance = 10^(-SNR_dB/10); E|H|^2=1.';
save(fullfile(outputDir, 'srdnn_results.mat'), 'out', '-v7');
fid = fopen(fullfile(outputDir, 'nmse_results.csv'), 'w');
fprintf(fid, 'snr_db,estimator,nmse,nmse_db,nmse_standard_error,mse,lmmse_theory_mse\n');
for s = 1:ns
    for k = 1:4
        fprintf(fid, '%g,%s,%.15g,%.15g,%.15g,%.15g,%.15g\n', snrDb(s), names{k}, nmse(s,k), 10*log10(nmse(s,k)), nmseSE(s,k), mse(s,k), theoryMse(s));
    end
end
fclose(fid);
if makePlots, plot_srdnn_results(out, outputDir); end
end

function y = super_resolution_stage(net, expandedPilots)
y = apply_residual_cnn(net, expandedPilots, []);
end

function y = denoising_stage(net, srImage, snrDb)
y = apply_residual_cnn(net, srImage, snrDb);
end

function y = apply_residual_cnn(net, image, snrDb)
[nf,nt,nb] = size(image);
y = complex(zeros(size(image)));
for component = 1:2
    if component == 1, plane = real(image); else, plane = imag(image); end
    x = zeros(25+~isempty(snrDb), nf*nt*nb);
    row = 0;
    for dt = -2:2
        tt = min(nt, max(1,(1:nt)+dt));
        for df = -2:2
            ff = min(nf, max(1,(1:nf)+df));
            row = row+1;
            x(row,:) = reshape(plane(ff,tt,:),1,[]);
        end
    end
    if ~isempty(snrDb), x(26,:) = snrDb/25; end
    a = max(0, bsxfun(@plus, net.W1*x, net.b1));
    b = max(0, bsxfun(@plus, net.W2*a, net.b2));
    residual = bsxfun(@plus, net.W3*b, net.b3);
    p = plane+reshape(residual,nf,nt,nb);
    if component == 1, y = p; else, y = y+1i*p; end
end
end
