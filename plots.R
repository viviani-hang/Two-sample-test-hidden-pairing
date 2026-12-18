# Hidden pairing figures. The workbook supplies all plotted statistics.
# Command line:
# Rscript --vanilla plots.R results.xlsx figures
#
# From the R console in the project directory:
# source("plots.R")
# save_hidden_pairing("figures", workbook = "results.xlsx")
# plot_hidden_pairing("continuous", workbook = "results.xlsx", scale = 1.2)
# read_figure_data("nhanes-distributions", workbook = "results.xlsx")
#
# Figure names below correspond to Figures 1--3 and Supplementary Figures S1--S6.
.user_lib <- file.path(Sys.getenv("USERPROFILE"), "AppData", "Local", "R",
                       "win-library", paste(R.version$major, strsplit(R.version$minor,
                       ".", fixed = TRUE)[[1]][1], sep = "."))
if (dir.exists(.user_lib)) .libPaths(c(.libPaths(), .user_lib))
if (!requireNamespace("readxl", quietly = TRUE))
  stop("Run install.packages('readxl') once, then source this file again.")

workbook_path <- getOption("hidden_pairing.workbook", "results.xlsx")
output_dir <- getOption("hidden_pairing.output", file.path(dirname(workbook_path), "figures"))
figure_sheets <- list(
  "moderate-shape-native" = "moderate_shape_summary",
  "continuous"           = "continuous",
  "binary-growing-paths" = "binary_growing_power",
  "nhanes-cdf-band"      = "nhanes_cdf_band",
  "kernel-native"        = "kernel_followup_summary",
  "kernel-matched"       = "kernel_followup_summary",
  "binary-size"          = "binary",
  "binary-power"         = "binary",
  "nhanes-distributions" = c(cdf = "nhanes_cdf_band", quantiles = "nhanes_quantiles")
)

read_figure_data <- function(name, workbook = workbook_path) {
  name <- match.arg(name, names(figure_sheets))
  if (!file.exists(workbook)) stop("Excel file not found: ", workbook)
  read_tab <- function(sheet) {
    as.data.frame(readxl::read_excel(workbook, sheet = sheet, progress = FALSE,
                                    .name_repair = "minimal"), stringsAsFactors = FALSE)
  }
  tabs <- figure_sheets[[name]]
  if (length(tabs) == 1L) return(read_tab(tabs))
  lapply(tabs, read_tab)
}

# All line colours are dark on white. Shapes and line patterns also identify
# methods in greyscale. Block and Block-SV use nested markers for equal values.
block <- c('Block','Block-adj','Block-SV','Split')
old <- c(block,'Full-LF','Full-Hoeffding','ED-ind')
full <- c('Block','Block-SV','Full-Strict','Full-Spectral','Full-Transport')
moderate <- c(full,'Full-DKW','Mean-Envelope')
couplings <- c('observed','independent','max_trace')
coupling_titles <- c('Symmetrized paired law','Independent arms','Maximum trace')
kernel_titles <- c('Observed-link reference','Independent arms','Maximum trace')
ink <- '#182836'
styles <- data.frame(
  row.names = c(block,'Full-Strict','Full-Spectral','Full-Transport','Full-DKW',
                'Mean-Envelope','Full-LF','Full-Hoeffding','ED-ind'),
  shape = c(21,25,22,24,4,23,8,6,7,18,2,3),
  line = c('solid','32','6212','83','13','3212','solid','11','6121','3133','511111','12'),
  color = c('#005A9C','#743E9B','#B43C00','#00715B','#293448','#743E9B',
            '#00715B','#896000','#A22966','#A22966','#896000','#293448'),
  fill = c('white','white','#B43C00','white','white','white','#00715B',
           'white','white','#A22966','white','white'),
  weight = c(1.85,1.8,1.75,1.9,1.85,2.0,2.15,1.85,1.75,1.95,1.85,1.9),
  marker = c(1.32,1.02,.70,1.09,1.12,1.12,1.08,1.04,1,1.15,1.04,1.06),
  stringsAsFactors = FALSE
)

# Each entry gives the page width and height (inches), panel rows, columns,
# legend rows and a flag for bottom placement of the legend.
geometry <- list(
  'binary-size'           = c(9.8, 6.4, 1, 1, 2, 0),
  'binary-power'          = c(12.3, 9.2, 2, 3, 2, 0),
  'continuous'            = c(12.8, 9.0, 2, 3, 1, 0),
  'kernel-native'         = c(12.2, 8.8, 2, 3, 1, 0),
  'kernel-matched'        = c(12.2, 5.6, 1, 3, 1, 0),
  'moderate-shape-native' = c(10.3, 9.7, 2, 2, 2, 0),
  'binary-growing-paths'  = c(12.1,11.1, 3, 3, 1, 1),
  'nhanes-distributions'  = c(10.9, 5.6, 1, 2, 0, 0),
  'nhanes-cdf-band'       = c(9.5,  5.7, 1, 1, 0, 0)
)
open_figure <- function(name, scale = 1) {
  g <- geometry[[name]]
  height <- g[2]; nr <- g[3]; nc <- g[4]; legend_rows <- g[5]
  panels <- matrix(seq_len(nr * nc), nr, nc, byrow = TRUE)
  if (legend_rows) {
    legend_height <- (1.00 + .34 * (legend_rows - 1)) * min(1,scale)
    if (g[6] == 1) {
      layout(rbind(panels, rep(nr * nc + 1L, nc)),
             heights = c(rep((height - legend_height) / nr, nr), legend_height))
    } else {
      layout(rbind(rep(1L, nc), panels + 1L),
             heights = c(legend_height, rep((height - legend_height) / nr, nr)))
    }
  } else layout(panels)
  par(cex = 1, fg = ink, col = ink, col.axis = ink, col.lab = ink,
      col.main = ink, family = 'sans', bg = 'white')
}

draw_legend <- function(methods, columns = length(methods), heading = 'Method') {
  st <- styles[methods, ]
  par(mar = rep(0, 4), xpd = NA, cex = 1)
  plot.new()
  legend('center', legend = methods, ncol = columns, title = heading, bty = 'n',
         title.font = 2, title.cex = 1.16, title.col = ink, text.col = ink,
         lty = st$line, lwd = st$weight, pch = st$shape, col = st$color, pt.bg = st$fill,
         cex = 1.07, text.width = 1.17 * max(strwidth(methods,cex=1.07)),
         seg.len = 2.6, pt.cex = st$marker * 1.1, pt.lwd = 1.55,
         x.intersp = .62, y.intersp = 1.10)
  par(xpd = FALSE)
}

panel <- function(xrange, yrange, xticks, xlabels = xticks, ylabels = TRUE,
                  percent = FALSE, logx = FALSE, title = '', xlab = '', ylab = '',
                  grid = FALSE, yticks = NULL, panel_label = '') {
  if (ylab == 'Alternative rejection probability') ylab <- 'Alternative rejection\nprobability'
  if (ylab == 'Postchallenge minus fasting (mg/dL)') ylab <- 'Postchallenge minus\nfasting (mg/dL)'
  if (ylab == 'Empirical cumulative probability') ylab <- 'Empirical cumulative\nprobability'
  two <- grepl('\n',ylab, fixed = TRUE)
  par(cex = 1, mar = c(if (nzchar(xlab)) 3.66 else 1.95, if (two) 5.38 else 4.28,
                       if (nzchar(title)) 2.05 else .85, .94),
      mgp = c(2.35, .59, 0), tcl = -.25, las = 1, xaxs = 'i', yaxs = 'i')
  plot.new()
  plot.window(xlim = xrange, ylim = yrange, log = if (logx) 'x' else '')
  if (is.null(yticks)) {
    yticks <- pretty(yrange, n = 4)
    yticks <- yticks[yticks >= yrange[1] & yticks <= yrange[2]]
  }
  if (grid) abline(h = yticks, col = '#D5DFE5', lwd = .8)
  axis(1, at = xticks, labels = xlabels, cex.axis = .98, lwd = .96, gap.axis = .35)
  fmt <- if (percent) paste0(format(100 * yticks, trim = TRUE), '%') else yticks
  axis(2, at = yrange, labels = FALSE, tcl = 0, lwd = .96)
  axis(2, at = yticks, labels = if (ylabels) fmt else FALSE, cex.axis = .98, lwd = .96)
  title(main = title, cex.main = 1.12, font.main = 2, line = .62)
  title(xlab = xlab, cex.lab = 1.17, line = 2.23)
  if (nzchar(ylab)) title(ylab = ylab, cex.lab = 1.15, line = if (two) 2.60 else 2.76)
  if (nzchar(panel_label)) {
    text(grconvertX(.035, from = 'nfc', to = 'user'),
         grconvertY(.98, from = 'nfc', to = 'user'), panel_label,
         adj = c(0, 1), font = 2, cex = 1.2, col = ink, xpd = TRUE)
  }
}

reference <- function(y) abline(h = y, col = '#505963', lty = '43', lwd = 1.22)
size_ylim <- function(data, minimum = .10, use_intervals = FALSE) {
  upper <- if (use_intervals) max(data$hi, .05) else max(data$rate, .05)
  c(-.003, max(minimum, ceiling(upper * 1.09 * 100) / 100))
}
power_ylim <- c(-.025, 1.03)
nlog <- c(15,40,90,200,675)

series <- function(data, method, x = 'N', intervals = 'none', positions = NULL, cex = .71,
                   expected = NULL) {
  data <- data[order(data[[x]]), , drop = FALSE]
  stopifnot(nrow(data) > 0L, !anyDuplicated(data[[x]]),
            all(is.finite(data$rate)), all(is.finite(data[[x]])))
  if (!is.null(expected)) stopifnot(nrow(data) == expected)
  xx <- if (is.null(positions)) data[[x]] else positions
  stopifnot(length(xx) == nrow(data))
  st <- styles[method, ]
  if (intervals != 'none') stopifnot(all(is.finite(data$lo)), all(is.finite(data$hi)))
  if (intervals == 'shade') {
    polygon(c(xx, rev(xx)), c(data$lo, rev(data$hi)), border = NA,
            col = adjustcolor(st$color, alpha.f = .085))
  } else if (intervals == 'bars') {
    segments(xx, data$lo, xx, data$hi, col = st$color, lwd = 1.0)
    usr <- par('usr')
    cap <- .009 * diff(usr[1:2])
    segments(xx - cap, data$lo, xx + cap, data$lo, col = st$color, lwd = 1.0)
    segments(xx - cap, data$hi, xx + cap, data$hi, col = st$color, lwd = 1.0)
  }
  lines(xx, data$rate, lty = st$line, lwd = st$weight, col = st$color)
  points(xx, data$rate, pch = st$shape, bg = st$fill, col = st$color,
         cex = 1.40 * cex * st$marker, lwd = 1.50, xpd = TRUE)
  invisible(data)
}

# The workbook supplies the rates, interval endpoints and analytic limits.
plots <- list()

plots[['binary-size']] <- function(d) {
  null <- d[d$path == 'null', ]
  draw_legend(old, 4)
  panel(c(-.64,.64), size_ylim(null, .14, TRUE), round(seq(-.6,.6,.2), 1),
        xlab = 'Hidden coupling', ylab = 'Null rejection probability')
  reference(.05)
  for (m in old) series(null[null$method == m, ], m, x = 'theta', intervals = 'bars', expected = 13)
}

plots[['binary-power']] <- function(d) {
  draw_legend(old, 4)
  panel_number <- 0L
  for (path in c('root','block')) for (theta in c(-.6,0,.6)) {
    panel_number <- panel_number + 1L
    panel(c(-.06,5.05), power_ylim, 0:5, title = sprintf('%s path, coupling %g', path, theta),
          xlab = if (path == 'block') 'h' else '',
          ylab = if (theta == -.6) 'Rejection probability' else '', ylabels = theta == -.6,
          panel_label = LETTERS[panel_number])
    reference(.05)
    for (m in old) {
      g <- d[d$theta == theta & d$method == m & d$path %in% c('null',path), ]
      series(g, m, x = 'h', cex = .65, expected = 11)
    }
  }
}

plots[['continuous']] <- function(d) {
  periods <- data.frame(model = rep(c('Gaussian','Cyclic'), each = 3),
                        alt = c('null','location','scale','null','rotation','rotation'),
                        rho = c(0,0,0,0,0,.45))
  draw_legend(block)
  for (i in seq_len(nrow(periods))) {
    cfg <- periods[i, ]
    g <- d[d$model == cfg$model & d$alternative == cfg$alt & d$rho == cfg$rho, ]
    is_null <- cfg$alt == 'null'
    limits <- if (is_null) size_ylim(g, .19, TRUE) else power_ylim
    panel(c(83,517), limits, c(100,300,500),
          title = sprintf('%s, %s, coupling %g', cfg$model, cfg$alt, cfg$rho),
          xlab = if (i > 3) 'N' else '', ylab = if (i %in% c(1,4)) 'Rejection probability' else '',
          panel_label = LETTERS[i])
    if (is_null) reference(.05)
    for (m in block) series(g[g$method == m, ], m, intervals = 'bars', expected = 3)
  }
}

plots[['kernel-native']] <- function(d) {
  draw_legend(full)
  native_null <- d[d$phase == 'null' & d$calibration == 'native', ]
  panel_number <- 0L
  for (phase in c('null','alternative')) for (i in seq_along(couplings)) {
    panel_number <- panel_number + 1L
    g <- d[d$phase == phase & d$calibration == 'native' & d$coupling == couplings[i], ]
    is_null <- phase == 'null'
    panel(c(14,730), if (is_null) size_ylim(native_null, .19, TRUE) else power_ylim, nlog,
          logx = TRUE, title = if (is_null) kernel_titles[i] else '', ylabels = i == 1,
          xlab = if (is_null) '' else 'Number of subjects N',
          ylab = if (i == 1) if (is_null) 'Null rejection' else 'Alternative rejection' else '',
          panel_label = LETTERS[panel_number])
    reference(if (is_null) .05 else .8)
    for (m in full) series(g[g$method == m, ], m, intervals = 'shade', expected = 10)
  }
}

plots[['kernel-matched']] <- function(d) {
  methods <- setdiff(full,'Full-Strict')
  draw_legend(methods)
  for (i in seq_along(couplings)) {
    g <- d[d$phase == 'alternative' & d$calibration == 'reference_matched' & d$coupling == couplings[i], ]
    titles <- c('Observed-link alternative', kernel_titles[2:3])
    panel(c(14,730), power_ylim, nlog, logx = TRUE, title = titles[i],
          ylabels = i == 1, xlab = 'Number of subjects N',
          ylab = if (i == 1) 'Reference-calibrated power' else '', panel_label = LETTERS[i])
    reference(.8)
    for (m in methods) series(g[g$method == m, ], m, intervals = 'shade', expected = 10)
  }
}

plots[['moderate-shape-native']] <- function(d) {
  draw_legend(moderate, 4)
  cases <- c('attenuated','equal_mean_shape')
  panel_number <- 0L
  for (i in seq_along(cases)) for (j in 2:3) {
    panel_number <- panel_number + 1L
    g <- d[d$case == cases[i] & d$coupling == couplings[j] & d$calibration == 'native', ]
    topic <- paste(c('Attenuated','Equal-mean shape')[i], '/', coupling_titles[j])
    panel(c(14,730), power_ylim, nlog, logx = TRUE, title = topic, ylabels = j == 2,
          xlab = if (i == 2) 'Number of subjects N' else '',
          ylab = if (j == 2) 'Alternative rejection probability' else '',
          panel_label = LETTERS[panel_number])
    reference(.8)
    for (m in moderate) series(g[g$method == m, ], m, cex = .65, expected = 10)
  }
}

plots[['binary-growing-paths']] <- function(d) {
  d <- d[d$grid == 'primary', ]
  methods <- c('Block','Block-SV','Split','Full-LF')
  labels <- c('Null rejection','Root path power','Block path power')
  paths <- c('null','root','block')
  panel_number <- 0L
  for (i in seq_along(paths)) for (theta in c(-.6,0,.6)) {
    panel_number <- panel_number + 1L
    g <- d[d$theta == theta & d$path == paths[i], ]
    upper <- if (i == 1) .14 else if (i == 2) .34 else 1.04
    across_couplings <- d[d$path == paths[i], ]
    upper <- max(upper, max(c(across_couplings$hi, across_couplings$limit)) * 1.045)
    panel(c(-.29,5.44), c(-.006,upper), c(0:4,5.03),
          xlabels = if (i == 3) c('1k','8k','64k','512k','4m','Inf.') else FALSE,
          ylabels = theta == -.6, percent = TRUE, grid = TRUE,
          title = if (i == 1) sprintf('Coupling %g', theta) else '',
          xlab = if (i == 3) 'Number of subjects N' else '',
          ylab = if (theta == -.6) labels[i] else '', panel_label = LETTERS[panel_number])
    if (i < 3) reference(.05) else for (m in c('Block','Split')) reference(g$limit[g$method == m][1])
    abline(v = 4.52, col = '#526175', lty = '12', lwd = 1.05)
    for (j in seq_along(methods)) {
      m <- methods[j]
      a <- series(g[g$method == m, ], m, intervals = 'bars', positions = 0:4 + (j - 2.5) * .047,
                  cex = .55, expected = 5)
      st <- styles[m, ]
      points(5.03 + (j - 2.5) * .091, a$limit[1], pch = st$shape, bg = st$fill, col = st$color, cex = .91 * st$marker, lwd = 1.5)
    }
  }
  draw_legend(methods)
}

plots[['nhanes-distributions']] <- function(d) {
  cdf <- d$cdf[order(d$cdf$threshold), ]
  tab <- d$quantiles[order(d$quantiles$probability), ]
  stopifnot(nrow(cdf) > 0L, !anyDuplicated(cdf$threshold), nrow(tab) == 19L,
            all(c('cdf_fasting', 'cdf_postchallenge') %in% names(cdf)),
            all(c('probability', 'difference_mg_dL', 'mean_difference_mg_dL') %in% names(tab)),
            all(is.finite(cdf$cdf_fasting)), all(is.finite(cdf$cdf_postchallenge)),
            all(is.finite(tab$probability)), all(is.finite(tab$difference_mg_dL)),
            is.finite(tab$mean_difference_mg_dL[1L]))
  panel(c(40,280), c(0,1.01), seq(40,280,60), xlab = 'Glucose (mg/dL)',
        ylab = 'Empirical cumulative probability', panel_label = 'A')
  abline(h = 1, lty = 2, col = '#89929B')
  lines(cdf$threshold, cdf$cdf_fasting, type = 's', col = '#005A9C', lwd = 2.2)
  lines(cdf$threshold, cdf$cdf_postchallenge, type = 's', col = '#B43C00', lwd = 2.2, lty = 2)
  legend('bottomright', c('Fasting','Postchallenge'), bty = 'n', lty = 1:2,
         title = 'Measurement', title.font = 2, title.cex = 1.1, lwd = 2.2,
         col = c('#005A9C','#B43C00'), cex = 1.0)
  panel(c(.03,.97), c(-20,100), c(.1,.3,.5,.7,.9), yticks = c(0,50,100),
        xlab = 'Marginal quantile', ylab = 'Postchallenge minus fasting (mg/dL)', panel_label = 'B')
  lines(tab$probability, tab$difference_mg_dL, col = '#005A9C', lwd = 2.05)
  points(tab$probability, tab$difference_mg_dL, pch = 21, bg = 'white',
         col = '#005A9C', cex = .98, lwd = 1.55)
  abline(h = tab$mean_difference_mg_dL[1L], col = '#B43C00', lty = 2, lwd = 2)
  legend('topleft', 'Mean difference', bty = 'n', lty = 2, col = '#B43C00', lwd = 2, cex = 1.0)
}

plots[['nhanes-cdf-band']] <- function(band) {
  band <- band[order(band$threshold), ]
  stopifnot(nrow(band) > 0L, all(diff(band$threshold) > 0),
            all(is.finite(band$cdf_post_minus_fasting)), all(is.finite(band$lower)),
            all(is.finite(band$upper)))
  par(cex = 1, mar = c(4.5, 5.0, 2.35, .85), las = 1,
      cex.axis = 1.02, cex.lab = 1.22, mgp = c(2.85,.66,0))
  range_x <- c(50,240)
  range_y <- c(-.4,.3)
  plot(NA, xlim = range_x, ylim = range_y, xlab = 'Glucose threshold (mg/dL)',
       ylab = expression(hat(F)[Y] * (t) - hat(F)[X] * (t)), bty = 'l', xaxs = 'i', yaxs = 'i')
  step_x <- rep(band$threshold, each = 2)[-1L]
  step_y <- function(y) rep(y, each = 2)[-(length(step_x)+1L)]
  polygon(c(step_x, rev(step_x)), c(step_y(band$lower), rev(step_y(band$upper))),
          col = '#C6E3F2', border = NA)
  abline(h = 0, lty = 2, lwd = 1.55, col = '#3E4955')
  lines(band$threshold, band$cdf_post_minus_fasting, type = 's', lwd = 2.35, col = '#004C81')
  legend('top', inset = c(0,-.094), legend = c('Postchallenge minus fasting', '95% simultaneous band'),
         xpd = NA, horiz = TRUE, bty = 'n', col = c('#004C81','#426C83'),
         pch = c(NA,22), pt.bg = c(NA,'#C6E3F2'), pt.cex = 1.6,
         lty = c(1,0), lwd = c(2.4,1), cex = 1.06)
}

plot_hidden_pairing <- function(name, file = NULL, scale = 1, workbook = workbook_path) {
  name <- match.arg(name, names(figure_sheets))
  stopifnot(length(scale) == 1L, is.finite(scale), scale > 0)
  d <- read_figure_data(name, workbook)
  size <- geometry[[name]] * max(1,scale)
  if (!is.null(file)) {
    grDevices::pdf(file, width = size[1], height = size[2], family = 'Helvetica',
                    pointsize = 12 * scale, useDingbats = FALSE, bg = 'white',
                    title = paste('Hidden pairing |', name))
    on.exit(grDevices::dev.off(), add = TRUE)
  } else if (interactive()) {
    grDevices::dev.new(width = size[1], height = size[2], pointsize = 12 * scale,
                       noRStudioGD = TRUE)
  }
  open_figure(name, scale)
  plots[[name]](d)
  invisible(d)
}

save_hidden_pairing <- function(directory = output_dir, scale = 1,
                                figures = names(figure_sheets), workbook = workbook_path) {
  if (!dir.exists(directory)) dir.create(directory, recursive = TRUE)
  stopifnot(dir.exists(directory), all(figures %in% names(figure_sheets)))
  for (name in figures) {
    file <- file.path(directory, paste0(name, '.pdf'))
    plot_hidden_pairing(name, file = file, scale = scale, workbook = workbook)
    message('Saved ', basename(file))
  }
  message('PDF folder: ', normalizePath(directory, winslash = '/'))
  invisible(directory)
}

if (sys.nframe() == 0L && !interactive()) {
  args <- commandArgs(trailingOnly = TRUE)
  if (identical(args, "--check")) quit(status = 0L)
  if (length(args) != 2L) stop("Usage: Rscript --vanilla plots.R results.xlsx figures")
  save_hidden_pairing(directory = args[2L], workbook = args[1L])
}
