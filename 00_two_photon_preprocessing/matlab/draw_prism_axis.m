function [main_axis_vector, main_axis_angle, p1, p2] = draw_prism_axis(img_gray)

figure; imshow(img_gray, []); title('Draw main axis (deep to superficial)');
h = drawline('Color', 'c', 'LineWidth', 2);
wait(h);  % Wait for user to finish

% Get the two points
points = h.Position;
p1 = points(1,:);
p2 = points(2,:);

% Compute vector and angle
v = p2 - p1;
main_axis_vector = v / norm(v);
main_axis_angle = atan2(main_axis_vector(2), main_axis_vector(1));

% Optional overlay
hold on;
plot([p1(1), p2(1)], [p1(2), p2(2)], 'c--', 'LineWidth', 1.5);
legend('Manual Main Axis');
end
