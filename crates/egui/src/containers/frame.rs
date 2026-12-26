//! Frame container

use crate::{
    InnerResponse, Response, Sense, Style, Ui, UiBuilder, UiKind, UiStackInfo, layers::ShapeIdx,
};
use epaint::{Color32, CornerRadius, Margin, MarginF32, Rect, Shadow, Shape, Stroke};

/// A Gaussian blur of the pixels behind a frame, tinted with the frame's fill.
///
/// Requires a renderer supporting [`epaint::Backdrop`]. The filter is disabled by default.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub struct Backdrop {
    /// Gaussian standard deviation in points. Nonpositive and nonfinite values disable blur.
    pub sigma: f32,
    /// Multiplier for the fill's opacity. Zero leaves only the blur, 255 keeps the full fill.
    pub tint_alpha: u8,
}

impl Backdrop {
    /// Keep the frame's normal fill without sampling anything behind it.
    pub const NONE: Self = Self {
        sigma: 0.0,
        tint_alpha: 0,
    };

    /// Whether the configured blur has a valid, positive width.
    pub fn is_enabled(self) -> bool {
        self.sigma.is_finite() && self.sigma > 0.0
    }
}

/// Popup colors independent of the window palette. The outline and optional inner
/// highlight each occupy one physical pixel, without changing the frame's layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub struct PopupSurface {
    /// Background before applying the backdrop's tint multiplier.
    pub fill: Color32,
    /// Color of the outermost pixel inside the popup.
    pub outline: Color32,
    /// Use transparent for a single outline.
    pub highlight: Color32,
}

/// How a frame paints the space reserved by its stroke.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum StrokeMode {
    /// Use the stroke's logical width.
    #[default]
    Points,
    /// Draw a one-pixel outline and a second pixel just inside it in the given color.
    Hairline { highlight: Color32 },
}

/// A frame around some content, including margin, colors, etc.
///
/// ## Definitions
/// The total (outer) size of a frame is
/// `content_size + inner_margin + 2 * stroke.width + outer_margin`.
///
/// Everything within the stroke is filled with the fill color (if any).
///
/// ```text
/// +-----------------^-------------------------------------- -+
/// |                 | outer_margin                           |
/// |    +------------v----^------------------------------+    |
/// |    |                 | stroke width                 |    |
/// |    |    +------------v---^---------------------+    |    |
/// |    |    |                | inner_margin        |    |    |
/// |    |    |    +-----------v----------------+    |    |    |
/// |    |    |    |             ^              |    |    |    |
/// |    |    |    |             |              |    |    |    |
/// |    |    |    |<------ content_size ------>|    |    |    |
/// |    |    |    |             |              |    |    |    |
/// |    |    |    |             v              |    |    |    |
/// |    |    |    +------- content_rect -------+    |    |    |
/// |    |    |                                      |    |    |
/// |    |    +-------------fill_rect ---------------+    |    |
/// |    |                                                |    |
/// |    +----------------- widget_rect ------------------+    |
/// |                                                          |
/// +---------------------- outer_rect ------------------------+
/// ```
///
/// The four rectangles, from inside to outside, are:
/// * `content_rect`: the rectangle that is made available to the inner [`Ui`] or widget.
/// * `fill_rect`: the rectangle that is filled with the fill color (inside the stroke, if any).
/// * `widget_rect`: is the interactive part of the widget (what sense clicks etc).
/// * `outer_rect`: what is allocated in the outer [`Ui`], and is what is returned by [`Response::rect`].
///
/// ## Usage
///
/// ```
/// # egui::__run_test_ui(|ui| {
/// egui::Frame::NONE
///     .fill(egui::Color32::RED)
///     .show(ui, |ui| {
///         ui.label("Label with red background");
///     });
/// # });
/// ```
///
/// ## Dynamic color
/// If you want to change the color of the frame based on the response of
/// the widget, you need to break it up into multiple steps:
///
/// ```
/// # egui::__run_test_ui(|ui| {
/// let mut frame = egui::Frame::default().inner_margin(4.0).begin(ui);
/// {
///     let response = frame.content_ui.label("Inside the frame");
///     if response.hovered() {
///         frame.frame.fill = egui::Color32::RED;
///     }
/// }
/// frame.end(ui); // Will "close" the frame.
/// # });
/// ```
///
/// You can also respond to the hovering of the frame itself:
///
/// ```
/// # egui::__run_test_ui(|ui| {
/// let mut frame = egui::Frame::default().inner_margin(4.0).begin(ui);
/// {
///     frame.content_ui.label("Inside the frame");
///     frame.content_ui.label("This too");
/// }
/// let response = frame.allocate_space(ui);
/// if response.hovered() {
///     frame.frame.fill = egui::Color32::RED;
/// }
/// frame.paint(ui);
/// # });
/// ```
///
/// Note that you cannot change the margins after calling `begin`.
#[doc(alias = "border")]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
#[must_use = "You should call .show()"]
pub struct Frame {
    // Fields are ordered inside-out.
    // TODO(emilk): add `min_content_size: Vec2`
    //
    /// Margin within the painted frame.
    ///
    /// Known as `padding` in CSS.
    #[doc(alias = "padding")]
    pub inner_margin: Margin,

    /// The background fill color of the frame, within the [`Self::stroke`].
    ///
    /// Known as `background` in CSS.
    #[doc(alias = "background")]
    pub fill: Color32,

    /// The width and color of the outline around the frame.
    ///
    /// The width of the stroke is part of the total margin/padding of the frame.
    #[doc(alias = "border")]
    pub stroke: Stroke,

    /// Affects painting only. Layout always uses the width of [`Self::stroke`].
    #[cfg_attr(feature = "serde", serde(default))]
    pub stroke_mode: StrokeMode,

    /// The rounding of the _outer_ corner of the [`Self::stroke`]
    /// (or, if there is no stroke, the outer corner of [`Self::fill`]).
    ///
    /// In other words, this is the corner radius of the _widget rect_.
    pub corner_radius: CornerRadius,

    /// Margin outside the painted frame.
    ///
    /// Similar to what is called `margin` in CSS.
    /// However, egui does NOT do "Margin Collapse" like in CSS,
    /// i.e. when placing two frames next to each other,
    /// the distance between their borders is the SUM
    /// of their other margins.
    /// In CSS the distance would be the MAX of their outer margins.
    /// Supporting margin collapse is difficult, and would
    /// requires complicating the already complicated egui layout code.
    ///
    /// Consider using [`crate::Spacing::item_spacing`]
    /// for adding space between widgets.
    pub outer_margin: Margin,

    /// Optional drop-shadow behind the frame.
    pub shadow: Shadow,

    /// Filter the background beneath the frame, before its shadow is drawn.
    #[cfg_attr(feature = "serde", serde(default))]
    pub backdrop: Backdrop,
}

#[test]
fn frame_size() {
    assert_eq!(
        core::mem::size_of::<Frame>(),
        48, // Includes the backdrop and stroke mode.
        "Frame changed size! If it shrank - good! Update this test. If it grew - bad! Try to find a way to avoid it."
    );
    assert!(
        core::mem::size_of::<Frame>() <= 64,
        "Frame is getting way too big!"
    );
}

/// ## Constructors
impl Frame {
    /// No colors, no margins, no border.
    ///
    /// This is also the default.
    pub const NONE: Self = Self {
        inner_margin: Margin::ZERO,
        stroke: Stroke::NONE,
        stroke_mode: StrokeMode::Points,
        fill: Color32::TRANSPARENT,
        corner_radius: CornerRadius::ZERO,
        outer_margin: Margin::ZERO,
        shadow: Shadow::NONE,
        backdrop: Backdrop::NONE,
    };

    /// No colors, no margins, no border.
    ///
    /// Same as [`Frame::NONE`].
    pub const fn new() -> Self {
        Self::NONE
    }

    /// For when you want to group a few widgets together within a frame.
    pub fn group(style: &Style) -> Self {
        Self::new()
            .inner_margin(6)
            .corner_radius(style.visuals.widgets.noninteractive.corner_radius)
            .stroke(style.visuals.widgets.noninteractive.bg_stroke)
    }

    pub fn side_top_panel(style: &Style) -> Self {
        Self::new()
            .inner_margin(Margin::symmetric(8, 2))
            .fill(style.visuals.panel_fill)
    }

    pub fn central_panel(style: &Style) -> Self {
        Self::new().inner_margin(8).fill(style.visuals.panel_fill)
    }

    /// The default frame for an [`crate::Window`].
    pub fn window(style: &Style) -> Self {
        Self::new()
            .inner_margin(style.spacing.window_margin)
            .corner_radius(style.visuals.window_corner_radius)
            .shadow(style.visuals.window_shadow)
            .backdrop(style.visuals.window_backdrop)
            .fill(style.visuals.window_fill())
            .stroke(style.visuals.window_stroke())
    }

    /// Menu frames share the popup appearance.
    pub fn menu(style: &Style) -> Self {
        Self::popup(style)
    }

    /// Build the default popup frame. A custom popup surface replaces the window colors
    /// but keeps the usual stroke width for placement, sizing and hit testing.
    pub fn popup(style: &Style) -> Self {
        let mut frame = Self::new()
            .inner_margin(style.spacing.menu_margin)
            .corner_radius(style.visuals.menu_corner_radius)
            .shadow(style.visuals.popup_shadow)
            .backdrop(style.visuals.popup_backdrop)
            .fill(style.visuals.window_fill())
            .stroke(style.visuals.window_stroke());
        if let Some(surface) = style.visuals.popup_surface {
            frame.fill = surface.fill;
            frame.stroke.color = surface.outline;
            frame.stroke_mode = StrokeMode::Hairline {
                highlight: surface.highlight,
            };
        }
        frame
    }

    /// A canvas to draw on.
    ///
    /// In bright mode this will be very bright,
    /// and in dark mode this will be very dark.
    pub fn canvas(style: &Style) -> Self {
        Self::new()
            .inner_margin(2)
            .corner_radius(style.visuals.widgets.noninteractive.corner_radius)
            .fill(style.visuals.extreme_bg_color)
            .stroke(style.visuals.window_stroke())
    }

    /// A dark canvas to draw on.
    pub fn dark_canvas(style: &Style) -> Self {
        Self::canvas(style).fill(Color32::from_black_alpha(250))
    }
}

/// ## Builders
impl Frame {
    /// Margin within the painted frame.
    ///
    /// Known as `padding` in CSS.
    #[doc(alias = "padding")]
    #[inline]
    pub fn inner_margin(mut self, inner_margin: impl Into<Margin>) -> Self {
        self.inner_margin = inner_margin.into();
        self
    }

    /// The background fill color of the frame, within the [`Self::stroke`].
    ///
    /// Known as `background` in CSS.
    #[doc(alias = "background")]
    #[inline]
    pub fn fill(mut self, fill: Color32) -> Self {
        self.fill = fill;
        self
    }

    /// The width and color of the outline around the frame.
    ///
    /// An explicit stroke replaces any hairline and inner highlight.
    /// The width of the stroke is part of the total margin/padding of the frame.
    #[inline]
    pub fn stroke(mut self, stroke: impl Into<Stroke>) -> Self {
        self.stroke = stroke.into();
        self.stroke_mode = StrokeMode::Points;
        self
    }

    /// The rounding of the _outer_ corner of the [`Self::stroke`]
    /// (or, if there is no stroke, the outer corner of [`Self::fill`]).
    ///
    /// In other words, this is the corner radius of the _widget rect_.
    #[inline]
    pub fn corner_radius(mut self, corner_radius: impl Into<CornerRadius>) -> Self {
        self.corner_radius = corner_radius.into();
        self
    }

    /// Margin outside the painted frame.
    ///
    /// Similar to what is called `margin` in CSS.
    /// However, egui does NOT do "Margin Collapse" like in CSS,
    /// i.e. when placing two frames next to each other,
    /// the distance between their borders is the SUM
    /// of their other margins.
    /// In CSS the distance would be the MAX of their outer margins.
    /// Supporting margin collapse is difficult, and would
    /// requires complicating the already complicated egui layout code.
    ///
    /// Consider using [`crate::Spacing::item_spacing`]
    /// for adding space between widgets.
    #[inline]
    pub fn outer_margin(mut self, outer_margin: impl Into<Margin>) -> Self {
        self.outer_margin = outer_margin.into();
        self
    }

    /// Handle `stroke` and `expansion` without affecting layout.
    ///
    /// This handles `expansion` by subtracting it from the outer margin and adding it to the
    /// inner margin. It also corrects for `stroke`, by subtracting the stroke width from `inner_margin`.
    ///
    /// Any stroke already on the frame is replaced, and its width is given back to the `inner_margin`,
    /// so calling this again to change the stroke is fine.
    /// The `expansion` is not tracked though, so it is applied on top of any earlier expansion.
    ///
    /// Use this when stroke or expansion might change on hover, and you don't want it to cause
    /// layout shifts.
    #[inline]
    pub fn apply_stroke_and_expansion_without_layout_shift(
        mut self,
        stroke: Stroke,
        expansion: f32,
    ) -> Self {
        self.outer_margin = self.outer_margin - Margin::from(expansion);
        self.inner_margin =
            self.inner_margin + Margin::from(expansion + self.stroke.width - stroke.width);
        self.stroke = stroke;
        self.stroke_mode = StrokeMode::Points;
        self
    }

    /// Optional drop-shadow behind the frame.
    #[inline]
    pub fn shadow(mut self, shadow: Shadow) -> Self {
        self.shadow = shadow;
        self
    }

    /// Filter the pixels behind this frame. Pass [`Backdrop::NONE`] to override a theme.
    ///
    /// Only uniform corner radii support blur. Other frames retain their normal fill.
    ///
    /// ```
    /// # egui::__run_test_ui(|ui| {
    /// egui::Frame::popup(ui.style())
    ///     .backdrop(egui::Backdrop { sigma: 10.0, tint_alpha: 160 })
    ///     .show(ui, |ui| ui.label("Frosted"));
    /// # });
    /// ```
    #[inline]
    pub fn backdrop(mut self, backdrop: Backdrop) -> Self {
        self.backdrop = backdrop;
        self
    }

    /// Opacity multiplier in gamma space.
    ///
    /// For instance, multiplying with `0.5`
    /// will make the frame half transparent.
    #[inline]
    pub fn multiply_with_opacity(mut self, opacity: f32) -> Self {
        if opacity <= 0.0 {
            self.backdrop = Backdrop::NONE;
        }
        self.fill = self.fill.gamma_multiply(opacity);
        self.stroke.color = self.stroke.color.gamma_multiply(opacity);
        if let StrokeMode::Hairline { highlight } = &mut self.stroke_mode {
            *highlight = highlight.gamma_multiply(opacity);
        }
        self.shadow.color = self.shadow.color.gamma_multiply(opacity);
        self
    }

    /// Make this frame invisible by setting background and stroke to transparent.
    ///
    /// Will not affect layout or contents.
    #[inline]
    pub fn invisible(mut self) -> Self {
        self.fill = Color32::TRANSPARENT;
        self.stroke.color = Color32::TRANSPARENT;
        self.stroke_mode = StrokeMode::Points;
        self.shadow = Shadow::NONE;
        self.backdrop = Backdrop::NONE;
        self
    }
}

/// ## Inspectors
impl Frame {
    /// How much extra space the frame uses up compared to the content.
    ///
    /// [`Self::inner_margin`] + [`Self::stroke`]`.width` + [`Self::outer_margin`].
    #[inline]
    pub fn total_margin(&self) -> MarginF32 {
        MarginF32::from(self.inner_margin)
            + MarginF32::from(self.stroke.width)
            + MarginF32::from(self.outer_margin)
    }

    /// Calculate the `fill_rect` from the `content_rect`.
    ///
    /// This is the rectangle that is filled with the fill color (inside the stroke, if any).
    pub fn fill_rect(&self, content_rect: Rect) -> Rect {
        content_rect + self.inner_margin
    }

    /// Calculate the `widget_rect` from the `content_rect`.
    ///
    /// This is the visible and interactive rectangle.
    pub fn widget_rect(&self, content_rect: Rect) -> Rect {
        content_rect + self.inner_margin + MarginF32::from(self.stroke.width)
    }

    /// Calculate the `outer_rect` from the `content_rect`.
    ///
    /// This is what is allocated in the outer [`Ui`], and is what is returned by [`Response::rect`].
    pub fn outer_rect(&self, content_rect: Rect) -> Rect {
        content_rect + self.inner_margin + MarginF32::from(self.stroke.width) + self.outer_margin
    }
}

// ----------------------------------------------------------------------------

pub struct Prepared {
    /// The frame that was prepared.
    ///
    /// The margin has already been read and used,
    /// but the rest of the fields may be modified.
    pub frame: Frame,

    /// This is where we will insert the frame shape so it ends up behind the content.
    where_to_put_background: ShapeIdx,

    /// Add your widgets to this UI so it ends up within the frame.
    pub content_ui: Ui,
}

impl Frame {
    /// Begin a dynamically colored frame.
    ///
    /// This is a more advanced API.
    /// Usually you want to use [`Self::show`] instead.
    ///
    /// See docs for [`Frame`] for an example.
    pub fn begin(self, ui: &mut Ui) -> Prepared {
        let where_to_put_background = ui.painter().add(Shape::Noop);
        let outer_rect_bounds = ui.available_rect_before_wrap();

        let mut max_content_rect = outer_rect_bounds - self.total_margin();

        // Make sure we don't shrink to the negative:
        max_content_rect.max.x = max_content_rect.max.x.max(max_content_rect.min.x);
        max_content_rect.max.y = max_content_rect.max.y.max(max_content_rect.min.y);

        let content_ui = ui.new_child(
            UiBuilder::new()
                .ui_stack_info(UiStackInfo::new(UiKind::Frame).with_frame(self))
                .max_rect(max_content_rect),
        );

        Prepared {
            frame: self,
            where_to_put_background,
            content_ui,
        }
    }

    /// Show the given ui surrounded by this frame.
    ///
    /// The returned [`InnerResponse::response`] will have the rect of the entire frame, including margins.
    pub fn show<R>(self, ui: &mut Ui, add_contents: impl FnOnce(&mut Ui) -> R) -> InnerResponse<R> {
        self.show_dyn(ui, Box::new(add_contents))
    }

    /// Show using dynamic dispatch.
    ///
    /// The returned [`InnerResponse::response`] will have the rect of the entire frame, including margins.
    pub fn show_dyn<'c, R>(
        self,
        ui: &mut Ui,
        add_contents: Box<dyn FnOnce(&mut Ui) -> R + 'c>,
    ) -> InnerResponse<R> {
        let mut prepared = self.begin(ui);
        let ret = add_contents(&mut prepared.content_ui);
        let response = prepared.end(ui);
        InnerResponse::new(ret, response)
    }

    /// Paint this frame at 1×. For hairlines on scaled displays use [`Self::paint_at_scale`].
    pub fn paint(&self, content_rect: Rect) -> Shape {
        self.paint_at_scale(content_rect, 1.0)
    }

    /// Paint at a positive, finite display scale. Resolve hairlines only after computing
    /// the logical bounds so that changing scale cannot resize or move the frame.
    pub fn paint_at_scale(&self, content_rect: Rect, pixels_per_point: f32) -> Shape {
        let Self {
            inner_margin: _,
            fill,
            mut stroke,
            stroke_mode,
            corner_radius,
            outer_margin: _,
            shadow,
            backdrop,
        } = *self;

        let widget_rect = self.widget_rect(content_rect);
        let highlight = match stroke_mode {
            StrokeMode::Points => Color32::TRANSPARENT,
            StrokeMode::Hairline { highlight } => {
                stroke.width = pixels_per_point.recip();
                highlight
            }
        };
        let blur = backdrop.is_enabled()
            && corner_radius.is_same()
            && !(backdrop.tint_alpha == 255 && fill.is_opaque());
        let fill = if blur {
            fill.gamma_multiply(f32::from(backdrop.tint_alpha) / 255.0)
        } else {
            fill
        };

        let frame_shape = Shape::Rect(epaint::RectShape::new(
            widget_rect,
            corner_radius,
            fill,
            stroke,
            epaint::StrokeKind::Inside,
        ));

        let count = 1
            + 2 * usize::from(blur)
            + usize::from(shadow != Shadow::NONE)
            + usize::from(highlight != Color32::TRANSPARENT);
        if count == 1 {
            return frame_shape;
        }

        // Capture before the shadow so its interior cannot darken the blurred background.
        let mut shapes = Vec::with_capacity(count);
        if blur {
            shapes.push(Shape::Backdrop(epaint::Backdrop::Capture {
                rect: widget_rect,
                sigma: backdrop.sigma,
            }));
        }
        if shadow != Shadow::NONE {
            shapes.push(Shape::Rect(shadow.as_shape(widget_rect, corner_radius)));
        }
        if blur {
            shapes.push(Shape::Backdrop(epaint::Backdrop::Paint {
                rect: widget_rect,
                radius: f32::from(corner_radius.nw),
                feather: 0.0,
                color: Color32::WHITE,
            }));
        }
        shapes.push(frame_shape);
        if highlight != Color32::TRANSPARENT {
            shapes.push(Shape::rect_stroke(
                widget_rect.shrink(stroke.width),
                corner_radius - 1,
                Stroke::new(stroke.width, highlight),
                epaint::StrokeKind::Inside,
            ));
        }
        Shape::Vec(shapes)
    }
}

impl Prepared {
    fn outer_rect(&self) -> Rect {
        let content_rect = self.content_ui.min_rect();
        content_rect
            + self.frame.inner_margin
            + MarginF32::from(self.frame.stroke.width)
            + self.frame.outer_margin
    }

    /// Allocate the space that was used by [`Self::content_ui`].
    ///
    /// This MUST be called, or the parent ui will not know how much space this widget used.
    ///
    /// This can be called before or after [`Self::paint`].
    pub fn allocate_space(&self, ui: &mut Ui) -> Response {
        ui.allocate_rect(self.outer_rect(), Sense::hover())
    }

    /// Paint the frame.
    ///
    /// This can be called before or after [`Self::allocate_space`].
    pub fn paint(&self, ui: &Ui) {
        let content_rect = self.content_ui.min_rect();
        let widget_rect = self.frame.widget_rect(content_rect);

        if ui.is_rect_visible(widget_rect) {
            let shape = self
                .frame
                .paint_at_scale(content_rect, ui.pixels_per_point());
            ui.painter().set(self.where_to_put_background, shape);
        }
    }

    /// Convenience for calling [`Self::allocate_space`] and [`Self::paint`].
    ///
    /// Returns the outer rect, i.e. including the outer margin.
    pub fn end(self, ui: &mut Ui) -> Response {
        self.paint(ui);
        self.allocate_space(ui)
    }
}

#[test]
fn popup_hairlines_respect_frame_overrides_and_opacity() {
    let mut style = Style::default();
    let window = Frame::window(&style);
    let original = Frame::popup(&style);
    let surface = PopupSurface {
        fill: Color32::from_white_alpha(200),
        outline: Color32::BLACK,
        highlight: Color32::from_white_alpha(150),
    };
    style.visuals.popup_surface = Some(surface);
    let popup = Frame::popup(&style).shadow(Shadow::NONE);
    assert_eq!(Frame::window(&style), window);
    assert_eq!(popup.total_margin(), original.total_margin());
    assert_eq!(popup.stroke(Stroke::NONE).stroke_mode, StrokeMode::Points);
    assert_eq!(popup.invisible().stroke_mode, StrokeMode::Points);

    let content = Rect::from_min_size(emath::Pos2::ZERO, emath::vec2(120.0, 80.0));
    let faded = popup.multiply_with_opacity(0.5);
    let Shape::Vec(shapes) = faded.paint_at_scale(content, 2.0) else {
        panic!("missing highlighted popup");
    };
    let [Shape::Rect(face), Shape::Rect(inner)] = shapes.as_slice() else {
        panic!("expected only the face and its inner highlight");
    };
    assert_eq!(face.rect, original.widget_rect(content));
    assert_eq!(face.fill, surface.fill.gamma_multiply(0.5));
    assert_eq!(
        face.stroke,
        Stroke::new(0.5, surface.outline.gamma_multiply(0.5))
    );
    assert_eq!(inner.rect, face.rect.shrink(0.5));
    assert_eq!(
        inner.stroke,
        Stroke::new(0.5, surface.highlight.gamma_multiply(0.5))
    );
}

#[test]
fn backdrop_only_tints_the_fill_and_preserves_frame_geometry() {
    use epaint::Backdrop as Op;

    let content = Rect::from_min_size(emath::Pos2::ZERO, emath::vec2(90.0, 55.0));
    let frame = Frame::new()
        .inner_margin(3)
        .outer_margin(8)
        .fill(Color32::WHITE)
        .corner_radius(4)
        .stroke(Stroke::new(1.0, Color32::BLACK));
    let effect = Backdrop {
        sigma: 6.5,
        tint_alpha: 160,
    };
    let filtered = frame.backdrop(effect);
    assert_eq!(filtered.outer_rect(content), frame.outer_rect(content));
    let Shape::Vec(shapes) = filtered.paint(content) else {
        panic!("expected backdrop commands");
    };
    let [
        Shape::Backdrop(Op::Capture { rect, sigma }),
        Shape::Backdrop(Op::Paint {
            rect: output,
            radius,
            feather: 0.0,
            ..
        }),
        Shape::Rect(surface),
    ] = shapes.as_slice()
    else {
        panic!("a shadowless frame should only capture, composite and paint its surface");
    };
    assert_eq!(*rect, frame.widget_rect(content));
    assert_eq!(rect, output);
    assert_eq!(rect, &surface.rect);
    assert_eq!(*sigma, effect.sigma);
    assert_eq!(*radius, 4.0);
    assert_eq!(surface.fill, Color32::from_white_alpha(160));
    assert_eq!(surface.stroke, frame.stroke);
}

#[test]
fn window_backdrop_is_optional_and_skips_unusable_filters() {
    let content = Rect::from_min_size(emath::Pos2::ZERO, emath::vec2(90.0, 55.0));
    let mut style = Style::default();
    let ordinary = Frame::window(&style);
    let effect = Backdrop {
        sigma: 10.0,
        tint_alpha: 160,
    };
    style.visuals.window_backdrop = effect;
    let window = Frame::window(&style);
    assert_eq!(window.backdrop, effect);
    assert_eq!(Frame::popup(&style).backdrop, Backdrop::NONE);
    assert_eq!(window.backdrop(Backdrop::NONE), ordinary);
    assert_eq!(window.invisible().backdrop, Backdrop::NONE);
    assert_eq!(window.multiply_with_opacity(0.0).backdrop, Backdrop::NONE);

    for sigma in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        let disabled = window.backdrop(Backdrop { sigma, ..effect });
        assert_eq!(disabled.paint(content), ordinary.paint(content));
    }
    let opaque = window.fill(Color32::WHITE).backdrop(Backdrop {
        tint_alpha: 255,
        ..effect
    });
    let asymmetric = window.corner_radius(CornerRadius {
        nw: 4,
        ..CornerRadius::ZERO
    });
    for fallback in [opaque, asymmetric] {
        assert_eq!(
            fallback.paint(content),
            fallback.backdrop(Backdrop::NONE).paint(content)
        );
    }
}
