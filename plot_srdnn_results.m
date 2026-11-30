function plot_srdnn_results(out, outputDir)
% Inspired by M. Ahmad, T. Shakeel, and S. Y. Shin, "Image super resolution
% based channel estimation for future wireless communication," Computer Networks, 2023.
% DOI: 10.1016/j.comnet.2023.110057.
if nargin < 2, outputDir = pwd; end
if ~exist(outputDir,'dir'), mkdir(outputDir); end
colors = [0.50 0.55 0.55;0.86 0.56 0.11;0.03 0.49 0.55;0.20 0.35 0.64];
markers = {'o','s','d','^'};
f = figure('Color','w','Position',[100 100 900 570]);
hold on;
for k = 1:4
    semilogy(out.snr_db,out.nmse(:,k),'Color',colors(k,:),'Marker',markers{k},'LineWidth',1.5,'MarkerSize',8,'DisplayName',out.estimator_names{k});
end
semilogy(out.snr_db,out.lmmse_theory_mse,'k:','LineWidth',1.1,'DisplayName','LMMSE theoretical MSE (unit mean power)');
set(gca,'YScale','log','FontSize',11,'XTick',out.snr_db);
grid on; xlabel('Pilot SNR (dB)'); ylabel('Ensemble NMSE (linear units)');
title('Sparse-pilot channel estimation: held-out results');
legend('Location','northeast');
savefig(f,fullfile(outputDir,'paper3_channel_nmse.fig'));
print(f,fullfile(outputDir,'paper3_channel_nmse.png'),'-dpng','-r200');
print(f,fullfile(outputDir,'paper3_channel_nmse.pdf'),'-dpdf','-bestfit');
f = figure('Color','w','Position',[100 100 1150 750]);
images = cell(6,1);
images{1} = real(out.example.h);
images{2} = nan(size(out.example.h));
images{2}(double(out.config.fp),double(out.config.tp)) = real(out.example.pilots);
names = [{'True channel, Re(H)','Noisy pilots, Re(H+n)'},out.estimator_names];
limit = max(abs(images{1}(:)));
for k = 1:4
    images{k+2} = real(out.example.estimates(:,:,k));
    limit = max(limit,max(abs(images{k+2}(:))));
end
limit = max(limit,max(abs(real(out.example.pilots(:)))));
for k = 1:6
    subplot(2,3,k); view = imagesc(images{k});
    set(view,'AlphaData',~isnan(images{k}));
    axis xy; caxis([-limit limit]); colorbar;
    xlabel('Time index'); ylabel('Subcarrier index');
    if k > 2
        diff = out.example.estimates(:,:,k-2)-out.example.h;
        value = 10*log10(sum(abs(diff(:)).^2)/sum(abs(out.example.h(:)).^2));
        title({names{k},sprintf('Frame NMSE: %.2f dB',value)});
    else
        title(names{k});
    end
end
colormap(parula(256));
sgtitle(sprintf('First test frame at %g dB pilot SNR',out.example.snr_db));
savefig(f,fullfile(outputDir,'paper3_channel_reconstruction.fig'));
print(f,fullfile(outputDir,'paper3_channel_reconstruction.png'),'-dpng','-r200');
print(f,fullfile(outputDir,'paper3_channel_reconstruction.pdf'),'-dpdf','-bestfit');
end
