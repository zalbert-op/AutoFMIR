# -*- coding: utf-8 -*-
"""训练损失日志器: experiments/<name>/loss_log.txt

设计 (2026-10-12):
  - 逐 print_freq 行记录: iter/epoch/lr/各损失分量/迭代耗时/时刻, 定宽对齐
  - 文件头带完整超参数块 (optimizer/scheduler/loss/ema/clip/数据集/网络)
  - 断点续训 -> 追加 [SESSION] 行继续记同一文件
  - 从零新训 -> 旧文件归档为 loss_log_archived_<时间>.txt, 新建文件
  - 每行写后即 flush, 崩溃不丢已记数据
  - 解析约定: [COLSPEC] 行声明列名, 数据行以 'DATA' 前缀 + 定宽列,
    analyze_training.py 按此解析 (新增损失分量自动兼容)
  - 所有文件操作吞异常: 日志器绝不允许弄崩训练
注: 崩溃若发生在首次存档 (save_checkpoint_freq) 之前, training_states
为空, 下次启动会被视作"从零新训"而归档本文件 —— 数据仍在归档件里。
"""
import os
import time


def _fmt(v, spec):
    try:
        return format(v, spec)
    except (TypeError, ValueError):
        return str(v)


class LossFileLogger:
    def __init__(self, opt, resume_iter=0):
        self.opt = opt
        self.name = opt.get('name', 'exp')
        root = (opt.get('path', {}).get('experiments_root')
                or os.path.join('experiments', self.name))
        self.root = root
        os.makedirs(root, exist_ok=True)
        self.path = os.path.join(root, 'loss_log.txt')
        self.fresh = int(resume_iter) == 0
        if self.fresh and os.path.exists(self.path):
            bak = self.path[:-4] + \
                f'_archived_{time.strftime("%Y%m%d_%H%M%S")}.txt'
            try:
                os.replace(self.path, bak)
            except PermissionError:
                bak = None       # 归档失败则追加 (罕见: 文件被占用)
                self.fresh = False
        self.fh = open(self.path, 'a', encoding='utf-8',
                       buffering=1)   # 行缓冲, 每行落盘
        self.cols = None
        if self.fresh:
            self._rule('=')
            self._raw(f'# Training Loss Log | {self.name} | '
                      f'created {time.strftime("%Y-%m-%d %H:%M:%S")}')
            self._rule('=')
        self.session(resume_iter)

    # ------------------------------------------------------------- header
    def _raw(self, s=''):
        self.fh.write(s + '\n')

    def _rule(self, ch='-'):
        self._raw(ch * 100)

    def hyperparams(self):
        """从 opt 抽取超参数块 (须在 create_model 之前构造: 模型会 pop 掉 type)。"""
        try:
            t = self.opt.get('train', {})
            net = self.opt.get('network_g', {})
            tr = self.opt.get('datasets', {}).get('train', {})
            va = self.opt.get('datasets', {}).get('val', {})

            def dstr(d):
                return ', '.join(f'{k}={v}' for k, v in (d or {}).items())

            net_str = f"{net.get('type')} ({dstr({k: v for k, v in net.items() if k != 'type'})})"
            tr_str = (f"{tr.get('type')}, batch={tr.get('batch_size_per_gpu')}, "
                      f"augment(h/v/r)={tr.get('use_hflip')}/"
                      f"{tr.get('use_vflip')}/{tr.get('use_rot')}")
            va_str = (f"{va.get('type')}, "
                      f"drop_bad_pairs={va.get('drop_bad_pairs')}")
            clip_str = (f"use={t.get('use_grad_clip')}, "
                        f"norm={t.get('grad_clip_norm', 1.0)}")
            self._rule()
            self._raw('[HYPERPARAMS] ' + time.strftime('%Y-%m-%d %H:%M:%S'))
            rows = [
                ('experiment', self.name),
                ('scale', self.opt.get('scale')),
                ('manual_seed', self.opt.get('manual_seed')),
                ('num_gpu', self.opt.get('num_gpu')),
                ('network_g', net_str),
                ('dataset.train', tr_str),
                ('total_iter', t.get('total_iter')),
                ('optimizer', dstr(t.get('optim_g'))),
                ('scheduler', dstr(t.get('scheduler'))),
                ('loss', dstr(t.get('pixel_opt'))),
                ('extra_loss', dstr(t.get('s3im_opt')) or '(none)'),
                ('ema_decay', t.get('ema_decay', 0)),
                ('grad_clip', clip_str),
                ('val_freq', self.opt.get('val', {}).get('val_freq')),
                ('val_dataset', va_str),
            ]
            for k, v in rows:
                self._raw(f'  {k:<16}: {v}')
        except Exception as e:      # noqa: BLE001
            self._raw(f'  [hyperparams dump failed: {e}]')

    def session(self, resume_iter):
        try:
            # 每个会话都带一份超参数快照: 续训改过配置 (如 ema 开关) 时,
            # 分析端取最新块即所见即所得
            self.hyperparams()
            self._rule()
            tag = ('fresh run (iter 0)' if int(resume_iter) == 0
                   else f'resume from iter {int(resume_iter)}')
            self._raw(f'[SESSION] {time.strftime("%Y-%m-%d %H:%M:%S")} '
                      f'start_iter={int(resume_iter)} ({tag})')
            self._rule()
            self.cols = None        # 新会话重发 COLSPEC
        except Exception:           # noqa: BLE001
            pass

    # ------------------------------------------------------------- rows
    def log_row(self, log_vars):
        """MessageLogger 在 pop 之前传入的完整 log_vars 快照。"""
        try:
            losses = sorted(k for k in log_vars
                            if k.startswith('l_')
                            and not hasattr(log_vars[k], 'shape'))
            if 'l_pix' in losses:
                losses.remove('l_pix')
                losses.insert(0, 'l_pix')
            if self.cols is None:
                self.cols = (['iter', 'epoch', 'lr'] + losses +
                             ['iter_s', 'data_s', 'clock'])
                self._raw('[COLSPEC] ' + ' '.join(self.cols))
                self._rule()
            vals = {
                'iter': _fmt(log_vars.get('iter', 0), '8d'),
                'epoch': _fmt(log_vars.get('epoch', 0), '4d'),
                'lr': ','.join(_fmt(v, '.2e')
                               for v in (log_vars.get('lrs') or [0])),
                'iter_s': _fmt(log_vars.get('time', float('nan')), '7.3f'),
                'data_s': _fmt(log_vars.get('data_time', float('nan')), '7.3f'),
                'clock': time.strftime('%H:%M:%S'),
            }
            for k in losses:
                vals[k] = _fmt(log_vars.get(k, float('nan')), '.4e')
            self._raw('DATA ' + ' '.join(str(vals.get(c, '-'))
                                         for c in self.cols))
        except Exception:           # noqa: BLE001
            pass

    def event(self, msg, it=None):
        """训练过程中的关键事件: 存档/验证/调度器重启等。"""
        try:
            itag = f'iter={it} ' if it is not None else ''
            self._raw(f"[EVENT] {time.strftime('%Y-%m-%d %H:%M:%S')} "
                      f'{itag}{msg}')
        except Exception:           # noqa: BLE001
            pass

    def close(self, msg='training finished'):
        try:
            self._rule()
            self._raw(f'[END] {time.strftime("%Y-%m-%d %H:%M:%S")} {msg}')
            self.fh.close()
        except Exception:           # noqa: BLE001
            pass
