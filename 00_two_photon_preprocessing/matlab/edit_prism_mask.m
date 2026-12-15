function mask_out = edit_prism_mask(baseImg, mask_in, varargin)
%EDIT_PRISM_MASK Interactively add to or subtract from a binary mask.
%
%   mask_out = edit_prism_mask(baseImg, mask_in)
%   mask_out = edit_prism_mask(baseImg, mask_in, 'PostprocessMode', mode)
%
% CONTROLS
%   a  : add a region (freehand or polygon)
%   s  : subtract a region
%   q  : finish editing
%
%   Click inside the figure before pressing a / s / q.
%
% Name-Value
%   'PostprocessMode' : 'none' (default), 'fill', or 'convhull_fill'
%     - 'none' preserves user edits exactly.
%     - 'fill' fills holes only.
%     - 'convhull_fill' applies convex hull then fill.

mask_out = mask_in;
ip = inputParser;
addParameter(ip, 'PostprocessMode', 'none', @(x) ischar(x) || isstring(x));
parse(ip, varargin{:});
postMode = lower(char(ip.Results.PostprocessMode));

hFig = figure('Name','Manual mask editor','Units','normalized',...
              'Position',[0.15 0.1 0.7 0.8]);

while true
    % Show current overlay
    clf;
    hBase = imshow(baseImg,[]); hold on;
    redMask = cat(3, ones(size(mask_out)), zeros(size(mask_out)), zeros(size(mask_out)));
    h = imshow(redMask);
    set(h, 'AlphaData', 0.25*mask_out);   % semi-transparent overlay
    title({'Manual mask editor'; ...
          'Press **a**: add  |  **s**: subtract  |  **q**: finish'}, ...
          'FontWeight','bold');

    % Wait for key
    waitforbuttonpress;
    key = get(hFig,'CurrentCharacter');

    switch lower(key)
        case 'a'   % ------ ADD mode ------
            choice = questdlg('Freehand or polygon?', ...
                              'Add region','Freehand','Polygon','Cancel','Freehand');
            if isempty(choice) || strcmp(choice,'Cancel'), continue; end
            if strcmp(choice,'Freehand')
                roi = drawfreehand(gca,'Color','g','FaceAlpha',0.1);
            else
                roi = drawpolygon(gca,'Color','g','FaceAlpha',0.1);
            end
            if ~isempty(roi)
                mask_out = mask_out | createMask(roi, hBase);
                delete(roi);
            end

        case 's'   % ------ SUBTRACT mode ------
            choice = questdlg('Freehand or polygon?', ...
                              'Subtract region','Freehand','Polygon','Cancel','Freehand');
            if isempty(choice) || strcmp(choice,'Cancel'), continue; end
            if strcmp(choice,'Freehand')
                roi = drawfreehand(gca,'Color','y','FaceAlpha',0.1);
            else
                roi = drawpolygon(gca,'Color','y','FaceAlpha',0.1);
            end
            if ~isempty(roi)
                mask_out = mask_out & ~createMask(roi, hBase);
                delete(roi);
            end

        case 'q'   % ------ Quit ------
            close(hFig);
            break;
    end
end

switch postMode
    case 'none'
        % Keep exact user-curated mask.
    case 'fill'
        mask_out = imfill(mask_out, 'holes');
    case 'convhull_fill'
        mask_out = bwconvhull(mask_out);
        mask_out = imfill(mask_out, 'holes');
    otherwise
        error('Unknown PostprocessMode: %s', postMode);
end
end
