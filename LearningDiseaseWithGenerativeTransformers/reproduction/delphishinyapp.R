# =============================================================================
# Delphi 疾病自然史模型 · R / Shiny 可视化演示（依据 Shmatko et al., Nature 647:248, 2025）
# 【修复版】修复记录：
#   1) [导致"② 建模参数"报错的主因] torch(R) 0.17.0 之前存在已知 bug：
#      nn_module() 的 initialize 参数若命名为 d 会直接崩溃
#      （官方 changelog: "Fixed dataset()/nn_module() crash when initialize parameter is named d", #1424）。
#      Block 与 Delphi 的 initialize 原均使用 function(d, ...)，实例化即崩。
#      现已重命名为 d_model / n_heads，全版本兼容。
#   2) calib_data(): 当抽样后无任何有效序列时返回 NULL，避免下游报错。
#   3) p_cal 校准图：预测概率过于集中导致分箱断点不足时，改用等宽分箱。
#   4) p_true 图：相关系数为 NA（常数向量）时显示 "—" 而不是报错。
#   5) events_df(): 全部个体均无事件时返回空数据框而非 NULL，避免 DT 报错。
#   6) p_auc / p_age 增加空数据保护。
#   7) [沙箱 R 4.6.2 + torch 0.17.0 实测修复] torch_gather 的索引在张量比较/求和后
#      可能不是 long；loss() 与 rates() 中显式 $to(dtype = torch_long())，
#      避免 "gather(): Expected dtype int32/int64 for index"。
# 运行：  install.packages(c("torch","shiny","DT","kernelshap","showtext")); torch::install_torch()
#         shiny::runApp("delphi_shiny")        # 或在本目录 R 控制台： shiny::runApp()
# 界面：① 数据  ② 建模参数  ③ 训练过程(实时损失曲线)  ④ 模型验证  ⑤ 预测与解释(概率、区间、轨迹、SHAP)
# 说明：数据为人工生成，不是真实患者；结果只说明代码学会了已知规律。
# =============================================================================
suppressPackageStartupMessages(library(torch))
.torch_ok <- FALSE; try(.torch_ok <- torch::torch_is_installed(), silent = TRUE)
if (!isTRUE(.torch_ok)) stop("未检测到 torch 计算后端：请先运行 torch::install_torch(type = 'cpu')，再重启 R 后运行本应用。")
args <- commandArgs(TRUE)
getarg <- function(k, d) { m <- grep(paste0("^--", k, "="), args, value = TRUE); if (length(m)) as.numeric(sub(".*=", "", m[1])) else d }
N_PEOPLE <- getarg("n_people", 10000); ITERS <- getarg("iters", 3000); BS <- getarg("bs", 128)
PAPER <- "--paper" %in% args
set.seed(0); torch_manual_seed(0)
DAYS <- 365.25

# ---- 1. 词表与"真实世界"参数（词元编号从 1 开始）--------------------------------
DIS <- data.frame(
  code = c("I21","E11","F32","C25","A41","J45","G30","K86","I10","N18","J44","K29"),
  name = c("急性心肌梗死","2型糖尿病","抑郁发作","胰腺癌","脓毒症","哮喘","阿尔茨海默病","其他胰腺疾病","原发性高血压","慢性肾病","慢阻肺","胃炎"),
  r = c(1.5e-3,4e-3,3e-3,1e-4,5e-4,2e-3,5e-5,6e-4,1.2e-2,2e-3,2.5e-3,4e-3),
  k = c(.065,.04,0,.08,.08,0,.17,.03,.045,.07,.06,.01),
  f = c(.4,.7,1.6,.8,.7,1.3,1.1,.9,.9,.8,.8,1), stringsAsFactors = FALSE)
ND <- nrow(DIS); OUT <- ND + 1; DEATHO <- OUT           # 结局 o(1..13)：12种病+死亡
IDX <- setNames(seq_len(OUT), c(DIS$code, "death"))
R0 <- c(DIS$r, 5e-3); K0 <- c(DIS$k, .095); FF <- c(DIS$f, .65)
PAD <- 1; NOEV <- 2; SEX0 <- 3; SMOKE0 <- 5; ALC0 <- 8; BMI0 <- 11; DIS0 <- 14
V <- DIS0 + OUT - 1                                       # 词表大小 26；结局 o ↔ 词元 DIS0+o-1
TOKNAME <- c("<pad>","无事件","女性","男性","不吸烟","偶尔吸烟","经常吸烟","饮酒少","饮酒适中","每日饮酒",
             "BMI<22","BMI22-28","BMI>28", paste(DIS$code, DIS$name), "死亡")
vec <- function(...) { a <- list(...); v <- numeric(OUT); for (k in names(a)) v[IDX[k]] <- a[[k]]; v }
SMOKE_E <- vec(death=.6, I21=.6, C25=.45, J45=.2, F32=.2, J44=1.2)
ALC_E <- vec(death=.26, A41=.26, C25=.18, F32=.33, K86=.5)
BMI_HI <- vec(E11=.9, I21=.4, I10=.6, death=.18, N18=.3); BMI_LO <- vec(death=.1)
life_log <- function(s, a, b) c(0,.5,1)[s+1]*SMOKE_E + c(0,.3,1)[a+1]*ALC_E + (if (b==0) BMI_LO else if (b==2) BMI_HI else 0)
W <- matrix(0, OUT, OUT); HL <- rep(99, OUT)             # W[i,j]：已患 i 对 j 的对数倍数；HL：半衰期(年)
setw <- function(src, ...) { a <- list(...); for (k in names(a)) W[IDX[src], IDX[k]] <<- a[[k]] }
setw("E11", I21=.7, death=.45, G30=.35, A41=.4, N18=.9, I10=.3); setw("I21", death=.9, N18=.3)
setw("F32", G30=.6, death=.35); setw("K86", C25=1.4, death=.25); setw("C25", death=5)
setw("A41", death=1.1); setw("J45", J44=.5); setw("I10", I21=.5, N18=.5, G30=.2)
setw("N18", death=.7, I21=.5); setw("J44", death=.6, A41=.4); setw("K29", C25=.3); setw("G30", death=.9)
HL[IDX[c("I21","C25","A41")]] <- c(3, 3, .7)

# ---- 2. 生成模拟数据：竞争指数模型逐人生成 --------------------------------------
simulate_person <- function(max_age = 80) {
  sex <- sample(0:1, 1); s <- sample(0:2, 1, prob=c(.5,.3,.2))
  a <- sample(0:2, 1, prob=c(.3,.5,.2)); b <- sample(0:2, 1, prob=c(.2,.5,.3))
  base <- log(R0) + (if (sex == 0) log(FF) else 0) + life_log(s, a, b)
  ev_age <- numeric(0); ev_o <- integer(0); present <- rep(FALSE, OUT); age <- 0
  while (age < max_age) {
    lr <- base + K0 * (age - 60)
    for (m in seq_along(ev_o)) lr <- lr + W[ev_o[m], ] * 0.5^((age - ev_age[m]) / HL[ev_o[m]])  # 影响随时间衰减
    lam <- exp(lr); lam[present] <- 0                         # 只记录首次发生
    tot <- sum(lam); dt <- rexp(1, tot)
    if (dt > 2) { age <- age + 2; next }                      # 无记忆性：每2年重算速率
    age <- age + dt; if (age >= max_age) break
    o <- sample.int(OUT, 1, prob = lam / tot); ev_age <- c(ev_age, age); ev_o <- c(ev_o, o)
    if (o == DEATHO) break
    present[o] <- TRUE
  }
  list(sex=sex, smoke=s, alc=a, bmi=b, enrol=runif(1, 40, 70), ev_age=ev_age, ev_o=ev_o, end=min(age, max_age))
}
save_csv <- function(people, path) {
  rows <- do.call(rbind, lapply(seq_along(people), function(i) { p <- people[[i]]
    if (!length(p$ev_o)) return(NULL)
    data.frame(id=i, sex=p$sex, smoke=p$smoke, alcohol=p$alc, bmi=p$bmi, age_days=round(p$ev_age*DAYS),
               token=TOKNAME[DIS0 + p$ev_o - 1]) }))
  write.csv(rows, path, row.names = FALSE, fileEncoding = "UTF-8")
}

# ---- 3. 把病例拆成 (年龄天数, 词元) 序列 ------------------------------------------
MAXLEN <- 64
build_seq <- function(p, cut = NULL, train = TRUE, n_pad = getOption('delphi.npad', 20)) {
  end <- p$end * DAYS; lim <- if (is.null(cut)) Inf else cut
  tl <- p$enrol * DAYS + (if (train) runif(1, -20, 40) * DAYS else 0)   # 生活方式词元时间随机化(论文做法)
  tl <- min(max(tl, 0), end); if (!is.null(cut)) tl <- max(min(tl, cut - 1), 0)
  ages <- c(0, tl, tl, tl); toks <- c(SEX0 + p$sex, SMOKE0 + p$smoke, ALC0 + p$alc, BMI0 + p$bmi)
  if (length(p$ev_o)) { ea <- p$ev_age * DAYS; keep <- ea < lim
    ages <- c(ages, ea[keep]); toks <- c(toks, DIS0 + p$ev_o[keep] - 1) }
  pd <- runif(n_pad, 0, 36525); pd <- pd[pd <= end & pd < lim]          # 平均每5年1个"无事件"
  ages <- c(ages, pd); toks <- c(toks, rep(NOEV, length(pd)))
  o <- order(ages); ages <- ages[o]; toks <- toks[o]
  if (length(ages) > MAXLEN) { k <- (length(ages) - MAXLEN + 1):length(ages); ages <- ages[k]; toks <- toks[k] }
  list(tok = toks, age = ages)
}
collate <- function(seqs) {
  B <- length(seqs); L <- max(sapply(seqs, function(s) length(s$tok)))
  tok <- matrix(PAD, B, L); age <- matrix(1e9, B, L)
  for (i in seq_len(B)) { n <- length(seqs[[i]]$tok); tok[i, 1:n] <- seqs[[i]]$tok; age[i, 1:n] <- seqs[[i]]$age }
  list(tok = torch_tensor(tok, dtype = torch_long()), age = torch_tensor(age, dtype = torch_float()))
}

# ---- 4. 模型：GPT-2 改造(连续年龄编码 + 指数等待时间 + 权重绑定) -----------------
# 【修复1】initialize 形参 d -> d_model, h -> n_heads（规避 torch<0.17 的 nn_module 崩溃 bug）
Block <- nn_module("Block",
  initialize = function(d_model, n_heads) {
    self$h <- n_heads; self$ln1 <- nn_layer_norm(d_model); self$qkv <- nn_linear(d_model, 3 * d_model); self$proj <- nn_linear(d_model, d_model)
    self$ln2 <- nn_layer_norm(d_model); self$fc1 <- nn_linear(d_model, 4 * d_model); self$fc2 <- nn_linear(4 * d_model, d_model)
  },
  forward = function(x, allowed) {            # allowed: (B,L,L) 布尔，TRUE=可关注
    B <- x$size(1); L <- x$size(2); d <- x$size(3); h <- self$h; hd <- d %/% h
    parts <- torch_split(self$qkv(self$ln1(x)), d, dim = 3)
    sp <- function(t) t$view(c(B, L, h, hd))$transpose(2, 3)
    q <- sp(parts[[1]]); k <- sp(parts[[2]]); v <- sp(parts[[3]])
    att <- torch_matmul(q, k$transpose(3, 4)) / sqrt(hd)
    att <- att$masked_fill(torch_logical_not(allowed$unsqueeze(2)), -Inf)
    y <- torch_matmul(nnf_softmax(att, dim = 4), v)$transpose(2, 3)$contiguous()$view(c(B, L, d))
    x <- x + self$proj(y)
    x + self$fc2(nnf_gelu(self$fc1(self$ln2(x))))
  })

Delphi <- nn_module("Delphi",
  initialize = function(d_model = 64, layers = 4, heads = 4) {   # 【修复1】d -> d_model
    K <- d_model %/% 2; periods <- 36525 * (365 / 36525)^((0:(K - 1)) / (K - 1))      # 100年→1年
    self$omega <- nn_buffer(torch_tensor(2 * pi / periods, dtype = torch_float()))
    self$wte <- nn_embedding(V, d_model); nn_init_normal_(self$wte$weight, std = .02)
    self$age_proj <- nn_linear(2 * K, d_model)                                       # 正余弦基函数的可训练线性组合
    self$blocks <- nn_module_list(lapply(seq_len(layers), function(i) Block(d_model, heads)))
    self$lnf <- nn_layer_norm(d_model)
    self$bias <- nn_parameter(torch_full(V, log(0.01)))
    pred <- rep(FALSE, V); pred[c(NOEV, DIS0:V)] <- TRUE                         # 可预测词元
    self$unpred <- nn_buffer(torch_tensor(!pred, dtype = torch_bool()))
    self$ok_f <- nn_buffer(torch_tensor(as.numeric(pred), dtype = torch_float()))
  },
  forward = function(tok, age) {
    B <- tok$size(1); L <- tok$size(2)
    ang <- age$clamp(max = 40000)$unsqueeze(3) * self$omega
    x <- self$wte(tok) + self$age_proj(torch_cat(list(torch_sin(ang), torch_cos(ang)), dim = 3))
    idx <- torch_arange(1, L, device = tok$device)
    allowed <- (idx$unsqueeze(1) <= idx$unsqueeze(2))$unsqueeze(1)$expand(c(B, L, L))   # 因果掩码
    for (i in seq_along(self$blocks)) x <- self$blocks[[i]](x, allowed)
    logits <- torch_matmul(self$lnf(x), self$wte$weight$t()) + self$bias                # 权重绑定；logit=log(每年发生率)
    logits$masked_fill(self$unpred, -Inf)
  },
  loss = function(tok, age) {
    logits <- self$forward(tok, age); B <- tok$size(1); L <- tok$size(2)
    cnt <- (age$unsqueeze(2) < age$unsqueeze(3))$sum(dim = 3)    # 比目标更早的词元个数(同一天不计)
    src <- cnt$clamp(min = 1)$to(dtype = torch_long())                # 从"最后一个更早的词元"预测(1起始下标)；【修复7】gather 索引必须 long
    tgt_ok <- nnf_embedding(tok, self$ok_f$unsqueeze(2))$squeeze(3) > 0.5
    valid <- torch_logical_and(cnt >= 1, tgt_ok)
    lg <- torch_gather(logits, 2, src$unsqueeze(3)$expand(c(B, L, V)))
    dt <- (age - torch_gather(age, 2, src)) / DAYS                # 距上一事件的年数
    dt <- torch_where(valid, dt, torch_zeros_like(dt))
    tsafe <- torch_where(valid, tok, torch_full_like(tok, NOEV))
    ce <- nnf_cross_entropy(lg$reshape(c(-1, V)), tsafe$reshape(-1), reduction = "none")$view(c(B, L))
    lse <- torch_logsumexp(lg, dim = 3)                           # log Σλ
    tl <- -(lse - torch_exp(lse) * dt)                            # 指数分布负对数似然
    vf <- valid$to(dtype = torch_float()); n <- vf$sum()$clamp(min = 1)
    list(ce = (ce * vf)$sum() / n, tl = (tl * vf)$sum() / n)
  })

rates <- function(model, tok, age) {         # 各词元发生率(次/年)，在每条序列最后一个词元处读取，返回 B×V 矩阵
  with_no_grad({
    lg <- model(tok, age); B <- tok$size(1)
    last <- (tok != PAD)$sum(dim = 2)$to(dtype = torch_long())       # 【修复7】gather/view 索引必须 long
    as_array(torch_exp(torch_gather(lg, 2, last$view(c(B, 1, 1))$expand(c(B, 1, V)))$squeeze(2)))
  })
}

# ---- 5. 训练 --------------------------------------------------------------------
make_batch <- function(people, idx) collate(lapply(idx, function(i) build_seq(people[[i]])))
train_model <- function(model, tr, va, iters, bs, warm = 200, lr_max = 6e-4, lr_min = 6e-5) {
  opt <- optim_adam(model$parameters, lr = lr_max)
  for (it in seq_len(iters)) {
    lr <- if (it <= warm) lr_max * it / warm else lr_min + .5 * (lr_max - lr_min) * (1 + cos(pi * (it - warm) / max(1, iters - warm)))
    opt$param_groups[[1]]$lr <- lr
    b <- make_batch(tr, sample.int(length(tr), bs)); l <- model$loss(b$tok, b$age); loss <- l$ce + l$tl
    opt$zero_grad(); loss$backward(); nn_utils_clip_grad_norm_(model$parameters, 1); opt$step()
    if (it %% 250 == 0 || it == 1) {
      vb <- make_batch(va, sample.int(length(va), 512)); vl <- with_no_grad(model$loss(vb$tok, vb$age))
      cat(sprintf("iter %5d | train ce %.3f time %.3f | val ce %.3f time %.3f\n", it, l$ce$item(), l$tl$item(), vl$ce$item(), vl$tl$item()))
    }
  }
}

# ---- 6. 评估：5岁段×性别分层 AUC ----------------------------------------------
auc_fn <- function(pos, neg) { r <- rank(c(pos, neg)); (sum(r[seq_along(pos)]) - length(pos) * (length(pos) + 1) / 2) / (length(pos) * length(neg)) }
eval_auc <- function(model, people, bs = 256) {
  pts <- list()
  for (pi in seq_along(people)) { p <- people[[pi]]
    for (br in 1:6) { lo <- 45 + 5 * br; t <- runif(1, lo, lo + 5)
      if (p$end > t) pts[[length(pts) + 1]] <- list(pi = pi, cut = t * DAYS, sex = p$sex, br = br, o = 0L, prior = p$ev_o[p$ev_age < t])  # 对照点
      for (m in seq_along(p$ev_o)) if (p$ev_age[m] >= lo && p$ev_age[m] < lo + 5)                                                           # 病例点：诊断前一刻
        pts[[length(pts) + 1]] <- list(pi = pi, cut = p$ev_age[m] * DAYS, sex = p$sex, br = br, o = p$ev_o[m], prior = integer(0)) } }
  S <- NULL
  for (i in seq(1, length(pts), by = bs)) { ids <- i:min(i + bs - 1, length(pts))
    seqs <- lapply(pts[ids], function(q) { s <- build_seq(people[[q$pi]], cut = q$cut, train = FALSE)
      list(tok = c(s$tok, NOEV), age = c(s$age, q$cut)) })
    b <- collate(seqs); S <- rbind(S, rates(model, b$tok, b$age)[, DIS0:V, drop = FALSE]) }
  Po <- sapply(pts, `[[`, "o"); Ps <- sapply(pts, `[[`, "sex"); Pb <- sapply(pts, `[[`, "br")
  res <- list()
  for (o in seq_len(OUT)) { aucs <- c(); npos <- 0
    for (sx in 0:1) for (br in 1:6) {
      pi_ <- which(Po == o & Ps == sx & Pb == br); ni_ <- which(Po == 0 & Ps == sx & Pb == br)
      ni_ <- ni_[!sapply(ni_, function(k) o %in% pts[[k]]$prior)]
      if (length(pi_) >= 2 && length(ni_) >= 2) { aucs <- c(aucs, auc_fn(S[pi_, o], S[ni_, o])); npos <- npos + length(pi_) } }
    if (length(aucs)) res[[as.character(o)]] <- c(mean(aucs), npos) }
  res
}

# ---- 7. 应用：预测概率、采样未来轨迹、区间 ----------------------------------------
history_seq <- function(p, age_years) { cut <- age_years * DAYS; s <- build_seq(p, cut = cut, train = FALSE)
  list(tok = c(s$tok, NOEV), age = c(s$age, cut)) }
risk_table <- function(model, tok, age, horizon) { b <- collate(list(list(tok = tok, age = age)))
  r <- rates(model, b$tok, b$age)[1, DIS0:V]; list(rate = r, prob = 1 - exp(-r * horizon)) }   # P = 1 - exp(-λT)

generate <- function(model, tok, age, end_days, step = 2) {   # 为每种结局抽一个指数等待时间，最短者发生
  present <- rep(FALSE, OUT); for (t in tok) if (t >= DIS0) present[t - DIS0 + 1] <- TRUE
  out <- list()
  repeat {
    n <- length(tok); i0 <- max(1, n - MAXLEN + 1); b <- collate(list(list(tok = tok[i0:n], age = age[i0:n])))
    lam <- rates(model, b$tok, b$age)[1, DIS0:V]; lam[present] <- 0
    dt <- rexp(OUT, pmax(lam, 1e-12)); o <- which.min(dt)
    if (dt[o] > step) { tok <- c(tok, NOEV); age <- c(age, age[length(age)] + step * DAYS)   # 间隔过长：插入"无事件"再重算
      if (age[length(age)] >= end_days) return(out); next }
    tn <- age[length(age)] + dt[o] * DAYS
    if (tn >= end_days) return(out)
    tok <- c(tok, DIS0 + o - 1); age <- c(age, tn); out[[length(out) + 1]] <- c(tn / DAYS, o)
    if (o == DEATHO) return(out)
    present[o] <- TRUE
  }
}
simulate_interval <- function(model, tok, age, horizon, batches = 20, per = 50) {   # 每批 per 次→一个比例；重复 batches 批
  end <- age[length(age)] + horizon * DAYS; props <- matrix(0, batches, OUT)
  for (b in seq_len(batches)) for (j in seq_len(per)) for (e in generate(model, tok, age, end)) props[b, e[2]] <- props[b, e[2]] + 1
  props <- props / per
  list(mean = colMeans(props), lo = apply(props, 2, quantile, .05), hi = apply(props, 2, quantile, .95))
}

# ---- 8. SHAP：遮蔽某条既往词元(换成"无事件")，观察目标结局 logit 的变化 -------------
explain <- function(model, tok, age, target_o, max_feat = 20) {
  n <- length(tok) - 1; feat <- seq(max(1, n - max_feat + 1), n); nf <- length(feat); L <- length(tok)
  ages_t <- torch_tensor(matrix(age, nrow = 1), dtype = torch_float())
  f <- function(object, X) {
    X <- as.matrix(X); m <- nrow(X); toks <- matrix(tok, nrow = m, ncol = L, byrow = TRUE)
    for (j in seq_len(nf)) { i <- feat[j]; off <- X[, j] < .5
      toks[off, i] <- if (tok[i] %in% c(SEX0, SEX0 + 1)) 2 * SEX0 + 1 - tok[i] else NOEV }      # 性别→另一性别；其余→无事件
    with_no_grad(as.numeric(as_array(model(torch_tensor(toks, dtype = torch_long()), ages_t$expand(c(m, L)))[, L, DIS0 + target_o - 1])))
  }
  cn <- paste0("t", seq_len(nf)); X <- matrix(1, 1, nf, dimnames = list(NULL, cn)); bg <- matrix(0, 2, nf, dimnames = list(NULL, cn))
  if (requireNamespace("kernelshap", quietly = TRUE)) {
    vals <- kernelshap::kernelshap(model, X, bg_X = bg, pred_fun = f, verbose = FALSE)$S[1, ]
  } else {                                                                                       # 备用：蒙特卡洛 Shapley
    vals <- numeric(nf); for (r in 1:40) { m <- matrix(0, 1, nf); prev <- f(NULL, m)
      for (j in sample.int(nf)) { m[1, j] <- 1; cur <- f(NULL, m); vals[j] <- vals[j] + (cur - prev) / 40; prev <- cur } }
  }
  o <- order(-abs(vals)); data.frame(token = tok[feat[o]], age_yr = age[feat[o]] / DAYS, fold = exp(vals[o]))
}


# =============================================================================
#                              Shiny 界面部分
# =============================================================================
library(shiny); library(DT)
FAM <- ""                                                  # 中文字体：优先用 showtext + Noto Sans SC（需联网下载一次）
if (requireNamespace("showtext", quietly = TRUE)) try({ showtext::font_add_google("Noto Sans SC", "noto"); showtext::showtext_auto(); FAM <- "noto" }, silent = TRUE)
pp <- function(...) par(family = FAM, ...)
COL <- c("#0b6b8a", "#c2410c", "#7a5ab5", "#1f7a4d", "#b3261e", "#c27a00", "#4b5563", "#d946a8", "#0e9f9f", "#6b7d00", "#2563eb", "#9a6b4f", "#111827")

events_df <- function(people, max_rows = 20000) {
  rows <- lapply(seq_along(people), function(i) { p <- people[[i]]
    if (!length(p$ev_o)) return(NULL)
    data.frame(人员 = i, 性别 = c("女", "男")[p$sex + 1], 年龄_岁 = round(p$ev_age, 1), 词元 = TOKNAME[DIS0 + p$ev_o - 1]) })
  d <- do.call(rbind, rows)
  if (is.null(d)) d <- data.frame(人员 = integer(), 性别 = character(), 年龄_岁 = numeric(), 词元 = character())   # 【修复5】防空表
  if (nrow(d) > max_rows) d[seq_len(max_rows), ] else d
}
true_rate <- function(p, age) {                           # 模拟世界的"真值"发生率(次/年)，用于检验模型是否学到规律
  lr <- log(R0) + (if (p$sex == 0) log(FF) else 0) + life_log(p$smoke, p$alc, p$bmi) + K0 * (age - 60)
  for (m in seq_along(p$ev_o)) if (p$ev_age[m] < age) lr <- lr + W[p$ev_o[m], ] * 0.5^((age - p$ev_age[m]) / HL[p$ev_o[m]])
  exp(lr)
}
calib_data <- function(model, people, n = 1500) {         # 随机取"仍存活的某一时刻"，比较 预测率 / 真值率 / 次年实际是否发生
  idx <- sample.int(length(people), min(n, length(people))); pred <- tru <- obs <- NULL
  seqs <- list(); keep <- list()
  for (i in idx) { p <- people[[i]]; t <- runif(1, 50, 78); if (p$end <= t) next
    seqs[[length(seqs) + 1]] <- history_seq(p, t); pres <- seq_len(OUT) %in% p$ev_o[p$ev_age < t]
    keep[[length(keep) + 1]] <- list(tr = true_rate(p, t), pres = pres,
      ob = as.numeric(seq_len(OUT) %in% p$ev_o[p$ev_age >= t & p$ev_age < t + 1])) }
  if (!length(seqs)) return(NULL)                          # 【修复2】无有效抽样
  for (s in seq(1, length(seqs), by = 256)) { ids <- s:min(s + 255, length(seqs)); b <- collate(seqs[ids])
    pred <- rbind(pred, rates(model, b$tok, b$age)[, DIS0:V, drop = FALSE]) }
  tru <- do.call(rbind, lapply(keep, `[[`, "tr")); obs <- do.call(rbind, lapply(keep, `[[`, "ob")); pres <- do.call(rbind, lapply(keep, `[[`, "pres"))
  pred[pres] <- NA; tru[pres] <- NA; obs[pres] <- NA
  list(pred = pred, tru = tru, obs = obs)
}
lr_at <- function(it, total, warm, lmax, lmin) if (it <= warm) lmax * it / warm else lmin + .5 * (lmax - lmin) * (1 + cos(pi * (it - warm) / max(1, total - warm)))

ui <- navbarPage("Delphi 疾病自然史模型 · R/Shiny 演示（模拟数据，仅供学习）", id = "nav",
  tabPanel("① 数据",
    sidebarLayout(sidebarPanel(width = 3,
      helpText("数据由代码按竞争指数模型生成(12种病+死亡)，不是真实患者。"),
      numericInput("n", "人数", 4000, 500, 50000, 500), numericInput("seed", "随机种子", 0),
      sliderInput("npad", "“无事件”填充：每100年个数（20≈每5年1个）", 0, 100, 20),
      actionButton("gen", "生成模拟数据", class = "btn-primary"), hr(),
      numericInput("pid", "查看第几位患者的词元序列", 1, 1, 100000), checkboxInput("trainmode", "按训练方式随机化(生活方式词元时间、填充位置)", FALSE)),
    mainPanel(verbatimTextOutput("dsum"),
      fluidRow(column(6, plotOutput("p_inc", height = 320)), column(6, plotOutput("p_age", height = 320))),
      h4("该患者被拆解成的 (年龄, 词元) 序列"), DTOutput("seqtab"),
      h4("全部疾病事件（长表，最多显示 2 万行）"), DTOutput("evtab")))),
  tabPanel("② 建模参数",
    sidebarLayout(sidebarPanel(width = 3,
      selectInput("d", "嵌入维度 d（论文 120）", c(32, 64, 96, 120), 64), sliderInput("layers", "Transformer 层数（论文 12）", 1, 12, 4),
      sliderInput("heads", "注意力头数（论文 12；须整除 d）", 1, 12, 4), sliderInput("iters", "训练迭代次数（论文 200,000）", 200, 20000, 2000, 100),
      sliderInput("bs", "批大小（论文 128）", 16, 256, 64, 16), numericInput("lr_max", "学习率上限（论文 6e-4）", 6e-4), numericInput("lr_min", "学习率下限（论文 6e-5）", 6e-5),
      numericInput("warm", "预热步数（论文 1000）", 200), actionButton("train", "开始训练", class = "btn-primary"), actionButton("stop", "停止")),
    mainPanel(h4("当前配置的参数量"), textOutput("nparams"),
      h4("模型在做什么"), tags$ul(
        tags$li("输入：(年龄天数, 词元) 序列 → 词元嵌入 + 正弦/余弦年龄编码 → Transformer 因果自注意力"),
        tags$li("输出：每个词元一个 logit，λ = exp(logit) 就是该疾病的每年发生率"),
        tags$li("下一个事件是谁：概率 = λᵢ / Σλ（softmax，交叉熵损失）"),
        tags$li("多久后发生：T* ~ 指数分布，率 = Σλ（指数似然损失）"),
        tags$li("性别、生活方式只作输入；同一天的事件从“最后一个更早的词元”预测")),
      helpText("提示：参数越大、迭代越多越慢；CPU 上建议先用默认值体验。")))),
  tabPanel("③ 训练过程", br(), strong(textOutput("status")), plotOutput("loss_plot", height = 380),
    helpText("左：下一个诊断的交叉熵（越低越好）；右：等待时间的指数负对数似然。曲线实时刷新；验证集用未参与训练的 20% 人群。")),
  tabPanel("④ 模型验证",
    sidebarLayout(sidebarPanel(width = 3, actionButton("eval", "运行验证", class = "btn-primary"),
      helpText("AUC：按 50–80 岁 5 岁段×性别分层，取诊断前一刻的预测率；对照为同龄同性别、此时未患该病者。"),
      helpText("因为数据是模拟的，我们还能把模型预测与‘真值发生率’直接对照——这在真实数据中做不到。")),
    mainPanel(fluidRow(column(6, plotOutput("p_auc", height = 380)), column(6, plotOutput("p_cal", height = 380))),
      plotOutput("p_true", height = 380), DTOutput("auctab")))),
  tabPanel("⑤ 预测与解释",
    sidebarLayout(sidebarPanel(width = 3,
      numericInput("vpid", "验证集中的第几位患者", 1, 1, 100000), actionButton("rand", "随机换一位"),
      sliderInput("page", "预测时的年龄", 40, 79, 60), sliderInput("hor", "预测时间窗（年）", 1, 20, 10), hr(),
      numericInput("batches", "区间：批数", 20, 5, 100), numericInput("per", "区间：每批模拟次数", 50, 10, 200), actionButton("iv", "计算预测区间"), br(), br(),
      actionButton("traj", "模拟 1 条未来轨迹"), br(), br(),
      selectInput("shap_o", "SHAP：解释哪个结局", setNames(seq_len(OUT), TOKNAME[DIS0:V - 0]), 4), actionButton("shap", "计算 SHAP")),
    mainPanel(h4("该患者的病史（模型输入）"), DTOutput("histtab"), h4("未来发病概率  P = 1 − exp(−λ·T)"),
      plotOutput("p_risk", height = 380), DTOutput("risktab"),
      h4("模拟的未来轨迹"), tableOutput("traj_tab"), h4("SHAP：既往词元如何推高/拉低风险"), plotOutput("p_shap", height = 340), DTOutput("shaptab")))),
  tabPanel("说明", br(), p("本应用演示论文 Shmatko et al., Nature 647:248 (2025) 的建模流程：数据→词元→训练→验证→预测与解释。"),
    tags$ul(tags$li("数据为人工生成，所得 AUC、风险倍数只说明代码学会了已知规律，不能用于任何医学结论。"),
      tags$li("区间反映随机性：同一个人要么发生要么不发生；它不是模型参数的不确定性。"),
      tags$li("SHAP 反映模型认为的统计关联，不是病因。"),
      tags$li("torch(R) < 0.17.0 的用户请放心：本修复版已规避 initialize 参数命名为 d 导致的 nn_module 崩溃。"))))

server <- function(input, output, session) {
  rv <- reactiveValues(people = NULL, tr = NULL, va = NULL, hist = NULL, running = FALSE, trained = FALSE, auc = NULL, cal = NULL, iv = NULL, ivkey = "", traj = NULL, shap = NULL, status = "尚未训练")
  ST <- new.env()

  ## ---- ① 数据 ----
  observeEvent(input$gen, {
    set.seed(input$seed); options(delphi.npad = input$npad); n <- input$n; ppl <- vector("list", n)
    withProgress(message = "生成模拟数据…", value = 0, { for (i in seq_len(n)) { ppl[[i]] <- simulate_person(); if (i %% 200 == 0) incProgress(200 / n) } })
    ntr <- floor(.8 * n); rv$people <- ppl; rv$tr <- ppl[1:ntr]; rv$va <- ppl[(ntr + 1):n]
    rv$trained <- FALSE; rv$hist <- NULL; rv$auc <- NULL; rv$cal <- NULL
    updateNumericInput(session, "pid", max = n); updateNumericInput(session, "vpid", max = n - ntr, value = 1)
  })
  output$dsum <- renderText({ req(rv$people); p <- rv$people
    sprintf("共 %d 人（训练 %d / 验证 %d）；疾病事件 %d 个；%.1f%% 在 80 岁前死亡；平均每人 %.1f 个事件", length(p), length(rv$tr), length(rv$va),
            sum(sapply(p, function(q) length(q$ev_o))), 100 * mean(sapply(p, function(q) DEATHO %in% q$ev_o)), mean(sapply(p, function(q) length(q$ev_o)))) })
  output$p_inc <- renderPlot({ req(rv$people); pp(mar = c(4, 9, 2, 1)); cnt <- table(factor(unlist(lapply(rv$people, `[[`, "ev_o")), levels = 1:OUT))
    barplot(rev(as.numeric(cnt)), names.arg = rev(TOKNAME[DIS0:V]), horiz = TRUE, las = 1, col = "#0b6b8a", main = "各结局的事件数", xlab = "人数") })
  output$p_age <- renderPlot({ req(rv$people); a <- unlist(lapply(rv$people, `[[`, "ev_age")); o <- unlist(lapply(rv$people, `[[`, "ev_o"))
    req(length(a))                                                                              # 【修复6】防空图
    pp(mar = c(4, 4, 2, 1))
    boxplot(a ~ factor(TOKNAME[DIS0 + o - 1], levels = TOKNAME[DIS0:V]), horizontal = TRUE, las = 1, cex.axis = .7, col = "#d9eef5", main = "首次发生年龄分布", xlab = "岁", ylab = "") })
  output$seqtab <- renderDT({ req(rv$people, input$pid <= length(rv$people)); s <- build_seq(rv$people[[input$pid]], train = input$trainmode)
    datatable(data.frame(序号 = seq_along(s$tok), 年龄_天 = round(s$age), 年龄_岁 = round(s$age / DAYS, 2), 词元 = TOKNAME[s$tok]), rownames = FALSE, options = list(pageLength = 8, dom = "tp")) })
  output$evtab <- renderDT({ req(rv$people); datatable(events_df(rv$people), rownames = FALSE, filter = "top", options = list(pageLength = 8)) })

  ## ---- ② 参数 ----
  output$nparams <- renderText({ if (as.numeric(input$d) %% input$heads != 0) return("⚠ 头数必须整除嵌入维度")
    m <- Delphi(as.numeric(input$d), input$layers, input$heads); sprintf("%s 个参数（论文 Delphi-2M 为约 220 万）", format(sum(sapply(m$parameters, function(p) p$numel())), big.mark = ",")) })

  ## ---- ③ 训练（分块执行，曲线实时刷新）----
  observeEvent(input$train, {
    if (is.null(rv$tr)) return(showNotification("请先在“① 数据”生成数据", type = "error"))
    d <- as.numeric(input$d); if (d %% input$heads != 0) return(showNotification("头数必须整除嵌入维度", type = "error"))
    torch_manual_seed(input$seed); options(delphi.npad = input$npad)
    ST$model <- Delphi(d, input$layers, input$heads); ST$opt <- optim_adam(ST$model$parameters, lr = input$lr_max); ST$it <- 0; ST$total <- input$iters; ST$stop <- FALSE
    rv$hist <- data.frame(it = integer(), ce = numeric(), tl = numeric(), vce = numeric(), vtl = numeric())
    rv$auc <- NULL; rv$cal <- NULL; rv$iv <- NULL; rv$shap <- NULL; rv$trained <- FALSE; rv$running <- TRUE; updateNavbarPage(session, "nav", "③ 训练过程")
  })
  observeEvent(input$stop, { ST$stop <- TRUE })
  observe({
    req(rv$running); invalidateLater(100, session)
    isolate({
      n <- min(10, ST$total - ST$it); l <- NULL
      for (k in seq_len(n)) { if (isTRUE(ST$stop)) break
        ST$it <- ST$it + 1; ST$opt$param_groups[[1]]$lr <- lr_at(ST$it, ST$total, input$warm, input$lr_max, input$lr_min)
        b <- make_batch(rv$tr, sample.int(length(rv$tr), input$bs)); l <- ST$model$loss(b$tok, b$age)
        ST$opt$zero_grad(); (l$ce + l$tl)$backward(); nn_utils_clip_grad_norm_(ST$model$parameters, 1); ST$opt$step() }
      if (!is.null(l)) { vb <- make_batch(rv$va, sample.int(length(rv$va), min(256, length(rv$va)))); vl <- with_no_grad(ST$model$loss(vb$tok, vb$age))
        rv$hist <- rbind(rv$hist, data.frame(it = ST$it, ce = l$ce$item(), tl = l$tl$item(), vce = vl$ce$item(), vtl = vl$tl$item()))
        rv$status <- sprintf("训练中：%d / %d 次迭代", ST$it, ST$total) }
      if (ST$it >= ST$total || isTRUE(ST$stop)) { rv$running <- FALSE; rv$trained <- TRUE; ST$model$eval(); rv$status <- sprintf("训练完成（%d 次迭代），可到“④ 模型验证”查看", ST$it) }
    })
  })
  output$status <- renderText(rv$status)
  output$loss_plot <- renderPlot({ h <- rv$hist; req(h, nrow(h) > 0); pp(mfrow = c(1, 2), mar = c(4, 4, 2, 1))
    matplot(h$it, cbind(h$ce, h$vce), type = "l", lty = 1, lwd = 2, col = c("#0b6b8a", "#c2410c"), xlab = "迭代", ylab = "交叉熵", main = "下一个诊断（哪种病）"); legend("topright", c("训练", "验证"), col = c("#0b6b8a", "#c2410c"), lwd = 2, bty = "n")
    matplot(h$it, cbind(h$tl, h$vtl), type = "l", lty = 1, lwd = 2, col = c("#0b6b8a", "#c2410c"), xlab = "迭代", ylab = "指数负对数似然", main = "等待时间（多久后）") })

  ## ---- ④ 验证 ----
  observeEvent(input$eval, {
    if (!rv$trained) return(showNotification("请先完成训练", type = "error"))
    withProgress(message = "评估 AUC 与校准…", { rv$auc <- eval_auc(ST$model, rv$va); rv$cal <- calib_data(ST$model, rv$va) })
  })
  aucdf <- reactive({ a <- req(rv$auc); if (!length(a)) return(data.frame(结局 = character(), AUC = numeric(), 病例数 = numeric()))
    data.frame(结局 = TOKNAME[DIS0 + as.integer(names(a)) - 1], AUC = round(sapply(a, `[`, 1), 3), 病例数 = sapply(a, `[`, 2)) })
  output$p_auc <- renderPlot({ df <- aucdf(); req(nrow(df) > 0)                                 # 【修复6】防空图
    df <- df[order(df$AUC), ]; pp(mar = c(4, 9, 3, 1))
    barplot(df$AUC, names.arg = df$结局, horiz = TRUE, las = 1, xlim = c(0, 1), col = "#0b6b8a", main = sprintf("分层 AUC（平均 %.3f）", mean(df$AUC)), xlab = "AUC（0.5=抛硬币）"); abline(v = .5, lty = 2) })
  output$auctab <- renderDT(datatable(aucdf(), rownames = FALSE, options = list(dom = "tp", pageLength = 13)))
  output$p_cal <- renderPlot({ cc <- req(rv$cal); pr <- 1 - exp(-as.vector(cc$pred)); ob <- as.vector(cc$obs); ok <- !is.na(pr) & !is.na(ob); pr <- pr[ok]; ob <- ob[ok]
    req(length(pr) > 10)
    br <- unique(quantile(pr, seq(0, 1, .1)))
    if (length(br) < 3) br <- seq(min(pr), max(pr) * 1.0001 + 1e-9, length.out = 6)             # 【修复3】预测过于集中时改等宽分箱
    g <- cut(pr, br, include.lowest = TRUE); mp <- tapply(pr, g, mean); mo <- tapply(ob, g, mean); pp(mar = c(4, 4, 3, 1))
    plot(mp, mo, log = "xy", pch = 19, col = "#0b6b8a", cex = 1.3, xlab = "模型预测的 1 年发生概率", ylab = "实际 1 年发生比例", main = "校准：越靠近对角线越好"); abline(0, 1, lty = 2) })
  output$p_true <- renderPlot({ cc <- req(rv$cal); ok <- which(!is.na(cc$pred) & !is.na(cc$tru) & cc$pred > 0); if (length(ok) > 4000) ok <- sample(ok, 4000)
    req(length(ok) > 2)
    col <- COL[col(cc$pred)[ok]]; pp(mar = c(4, 4, 3, 1))
    r <- suppressWarnings(cor(log(cc$tru[ok]), log(cc$pred[ok])))                               # 【修复4】常数向量时 cor 为 NA
    r_txt <- if (is.na(r)) "—" else sprintf("%.2f", r)
    plot(cc$tru[ok], cc$pred[ok], log = "xy", pch = 16, cex = .5, col = adjustcolor(col, .5), xlab = "模拟世界的真值发生率（次/年）", ylab = "模型预测发生率（次/年）",
         main = sprintf("模型 vs 真值（对数相关 r = %s；颜色=结局）", r_txt)); abline(0, 1, lty = 2) })

  ## ---- ⑤ 预测与解释 ----
  observeEvent(input$rand, updateNumericInput(session, "vpid", value = sample.int(length(rv$va), 1)))
  patient <- reactive({ req(rv$trained, rv$va, input$vpid <= length(rv$va)); p <- rv$va[[input$vpid]]
    validate(need(p$end > input$page, "该患者在此年龄前已死亡或观察结束，请调小年龄或换一位"))
    h <- history_seq(p, input$page); list(p = p, h = h, rt = risk_table(ST$model, h$tok, h$age, input$hor)) })
  key <- reactive(paste(input$vpid, input$page, input$hor))
  output$histtab <- renderDT({ x <- patient(); k <- x$h$tok != NOEV
    datatable(data.frame(年龄_岁 = round(x$h$age[k] / DAYS, 1), 词元 = TOKNAME[x$h$tok[k]]), rownames = FALSE, options = list(dom = "tp", pageLength = 6)) })
  output$p_risk <- renderPlot({ x <- patient(); pr <- x$rt$prob; tr <- 1 - exp(-true_rate(x$p, input$page) * input$hor); tr[seq_len(OUT) %in% x$p$ev_o[x$p$ev_age < input$page]] <- NA
    iv <- if (identical(rv$ivkey, key())) rv$iv else NULL; top <- max(pr, tr, iv$hi, na.rm = TRUE); pp(mar = c(8, 4, 3, 1))
    b <- barplot(pr, names.arg = TOKNAME[DIS0:V], las = 2, col = "#0b6b8a", ylim = c(0, top * 1.1), ylab = sprintf("未来 %d 年发生概率", input$hor), main = "蓝柱=模型预测；黑点=模拟世界真值(近似)；红线=模拟 5–95% 区间")
    points(b, tr, pch = 19, cex = 1.3)
    if (!is.null(iv)) arrows(b, iv$lo, b, iv$hi, angle = 90, code = 3, length = .05, col = "#b3261e", lwd = 2) })
  output$risktab <- renderDT({ x <- patient(); tr <- 1 - exp(-true_rate(x$p, input$page) * input$hor)
    datatable(data.frame(结局 = TOKNAME[DIS0:V], 每年发生率_λ = round(x$rt$rate, 5), 模型概率_pct = round(100 * x$rt$prob, 2), 真值近似_pct = round(100 * tr, 2)),
      rownames = FALSE, options = list(dom = "tp", pageLength = 13, order = list(list(2, "desc")))) })
  observeEvent(input$iv, { x <- patient(); withProgress(message = "模拟中（可能需要几十秒）…", { rv$iv <- simulate_interval(ST$model, x$h$tok, x$h$age, input$hor, input$batches, input$per); rv$ivkey <- key() }) })
  observeEvent(input$traj, { x <- patient(); tr <- generate(ST$model, x$h$tok, x$h$age, x$h$age[length(x$h$age)] + input$hor * DAYS)
    rv$traj <- if (length(tr)) data.frame(年龄_岁 = round(sapply(tr, `[`, 1), 1), 事件 = TOKNAME[DIS0 + sapply(tr, `[`, 2) - 1]) else data.frame(提示 = "时间窗内未发生所列疾病") })
  output$traj_tab <- renderTable(rv$traj)
  observeEvent(input$shap, { x <- patient(); withProgress(message = "计算 SHAP …", {
    ex <- explain(ST$model, x$h$tok, x$h$age, as.integer(input$shap_o)); ex$token <- TOKNAME[ex$token]; rv$shap <- ex }) })
  output$p_shap <- renderPlot({ ex <- req(rv$shap); ex <- ex[order(abs(log(ex$fold))), ]; pp(mar = c(4, 10, 3, 1))
    barplot(log(ex$fold), names.arg = sprintf("%s (%.0f岁)", ex$token, ex$age_yr), horiz = TRUE, las = 1, col = ifelse(ex$fold > 1, "#b3261e", "#1f7a4d"),
            main = "log(风险倍数)：右=推高，左=降低", xlab = "log(×倍数)") ; abline(v = 0) })
  output$shaptab <- renderDT({ ex <- req(rv$shap); datatable(data.frame(词元 = ex$token, 年龄_岁 = round(ex$age_yr, 1), 风险倍数 = round(ex$fold, 2)), rownames = FALSE, options = list(dom = "tp", pageLength = 8)) })
}
shinyApp(ui, server)
