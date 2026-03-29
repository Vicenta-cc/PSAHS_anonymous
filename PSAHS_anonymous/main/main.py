"""
Same as main.py but additionally:
- Plots all seeds in one 3x2 figure (one subplot per seed, up to 6).
- Optional noisy pseudo-labels: with --noise_pct, that pct of agreed nodes (randomly chosen) get random pseudo-labels (used for training).
Figure saved as acc_curves_{noise_pct}.{ext}.
"""
import json
import torch
import argparse
import matplotlib.pyplot as plt
import numpy as np
import random
import os
import sys

sys.path.append('..')

from Utils.pre_data import datasets
from Utils import utils

# Import everything from main except we override train and (when using noise) train_one_epoch
import main as main_module

device = main_module.device
evaluate = main_module.evaluate
evaluate_dataset = main_module.evaluate_dataset
evaluate_dataset_multi = main_module.evaluate_dataset_multi
get_avg_std_report = main_module.get_avg_std_report
models = main_module.models


def train_one_epoch_with_noise(model, mlp_model, src_data, tgt_data, args, opt, scheduler, epoch):
    """Same as main.train_one_epoch but assigns random pseudo-labels to noise_pct% of agreed nodes (used for training).
    Returns (loss, agreed_mask): agreed_mask is the per-epoch agreed (GNN==MLP) mask when reweight is active, else None."""
    src_data = src_data.to(device)
    tgt_data = tgt_data.to(device)
    agreed_mask_this_epoch = None
    mlp_model.eval()
    with torch.no_grad():
        tgt_mlp_embed, tgt_mlp_pred = mlp_model.forward(tgt_data)

    _, mlp_pred_tgt = tgt_mlp_pred.max(dim=1)

    if args.reweight and epoch >= (args.start_epoch - 1):
        # tgt_data.y_hat.fill_(-1)  # new

        '''Version 3: MLP accuracy tweak'''
        # my_generator = torch.Generator(device=tgt_data.y.device).manual_seed(123)
        # num_noise = max(1, int(50 / 100 * tgt_data.num_nodes))
        # perm = torch.randperm(tgt_data.num_nodes, device=tgt_data.y.device, generator=my_generator)
        # wrong_idx = perm[:num_noise]
        # num_classes = tgt_mlp_pred.size(1)
        # random_labels = torch.randint(0, num_classes, (len(wrong_idx),), device=wrong_idx.device, dtype=tgt_data.y_hat.dtype)
        # mlp_pred_tgt[wrong_idx] = random_labels
        '''original: GNN==MLP agreement'''
        _, [pred_tgt, _] = model.forward(tgt_data, 1)
        confidence, pred_tgt = pred_tgt.max(dim=1)
        mask = pred_tgt == mlp_pred_tgt
        agreed_mask_this_epoch = mask  # for per-epoch pseudo-label accuracy
        tgt_data.y_hat_[mask] = mlp_pred_tgt[mask]
        tgt_data.y_hat = tgt_data.y_hat_.clone()

        '''new: add GNN and MLP pred (softmax), threshold 2/num_class'''
        # num_class = tgt_mlp_pred.size(1)
        # threshold = 2.0 / num_class
        # _, [pred_tgt_logits, _] = model.forward(tgt_data, 1)
        # gnn_probs = torch.nn.functional.softmax(pred_tgt_logits, dim=1)
        # mlp_probs = torch.nn.functional.softmax(tgt_mlp_pred, dim=1)
        # combined = gnn_probs + mlp_probs
        # max_val, pred_class = combined.max(dim=1)
        # mask = max_val > threshold
        # agreed_mask_this_epoch = mask
        # tgt_data.y_hat[mask] = pred_class[mask]

        # Noisy nodes: noise_pct% of agreed nodes (randomly chosen); assign random pseudo-labels (no-op when noise_pct=0)
        noise_pct = getattr(args, 'noise_pct', 0)
        if noise_pct > 0 and mask.any():
            agreed_idx = torch.where(mask)[0]
            '''Version 1: reselect wrong_idx every epoch (uncomment to test)'''
            # num_noise = max(1, int(noise_pct / 100 * len(agreed_idx)))
            # perm = torch.randperm(len(agreed_idx), device=agreed_idx.device)
            # wrong_idx = agreed_idx[perm[:num_noise]]
            # num_classes = tgt_mlp_pred.size(1)
            # random_labels = torch.randint(0, num_classes, (len(wrong_idx),), device=wrong_idx.device, dtype=tgt_data.y_hat.dtype)
            # tgt_data.y_hat[wrong_idx] = random_labels

            '''Version 2: fix wrong_idx at first reweight epoch, reuse if still agreed'''
            # if not hasattr(tgt_data, 'noisy_node_indices'):
            #     num_noise = max(1, int(noise_pct / 100 * len(agreed_idx)))
            #     perm = torch.randperm(len(agreed_idx), device=agreed_idx.device)
            #     tgt_data.noisy_node_indices = agreed_idx[perm[:num_noise]].clone()
            # wrong_idx = tgt_data.noisy_node_indices.to(mask.device)
            # still_agreed = wrong_idx[mask[wrong_idx]]
            # if len(still_agreed) > 0:
            #     num_classes = tgt_mlp_pred.size(1)
            #     random_labels = torch.randint(0, num_classes, (len(still_agreed),), device=still_agreed.device, dtype=tgt_data.y_hat.dtype)
            #     tgt_data.y_hat[still_agreed] = random_labels

        if (epoch - 1) % args.rw_freq == 0:
            datasets.adjust_graph_structure_fast_target_Plabel(tgt_data, h_thresh=args.h_threshold)
            tgt_data = tgt_data.to(device)

    DA_alpha = min((args.alphatimes * (epoch + 1) / args.epochs), args.alphamin)
    [GNN_embed_src, final_embed_src], [pred_src, pred_domain_src] = model.forward(src_data, DA_alpha)
    [GNN_embed_tgt, final_embed_tgt], [pred_tgt, pred_domain_tgt] = model.forward(tgt_data, DA_alpha)

    mask_src = src_data.source_training_mask
    label_src = src_data.y[mask_src]
    pred_src = pred_src[mask_src]
    pred_domain_src = pred_domain_src[src_data.source_mask]
    pred_domain_tgt = pred_domain_tgt[tgt_data.target_mask]
    domain_label_src = torch.zeros_like(pred_domain_src)
    domain_label_tgt = torch.ones_like(pred_domain_tgt)

    cls_loss_src = utils.CE_loss(pred_src, label_src)
    domain_loss_src = utils.BCE_loss(pred_domain_src, domain_label_src)
    domain_loss_tgt = utils.BCE_loss(pred_domain_tgt, domain_label_tgt)

    loss = cls_loss_src + 1 * (domain_loss_src + domain_loss_tgt)
    opt.zero_grad()
    loss.backward()
    opt.step()
    scheduler.step()
    return loss, agreed_mask_this_epoch


def compute_pseudo_label_accuracy(tgt_data, output_dim, agreed_mask=None):
    """Per-epoch pseudo-label accuracy: correct (y_hat == y) among agreed nodes this epoch / agreed count this epoch.
    agreed_mask: boolean mask of agreed nodes (GNN==MLP) for the current epoch; if None, returns None."""
    if agreed_mask is None:
        return None
    agreed_mask = agreed_mask.to(tgt_data.y_hat.device)
    y_hat = tgt_data.y_hat
    y = tgt_data.y
    valid = agreed_mask & (y < output_dim)
    n_agreed = valid.sum().item()
    if n_agreed == 0:
        return None
    correct = (y_hat[valid] == y[valid]).sum().item()
    return correct / n_agreed


def train(source_dataset, target_dataset, args, seed):
    directory = args.dir_name
    parent_dir = "./"
    path = os.path.join(parent_dir, directory)
    isdir = os.path.isdir(path)

    if isdir == False:
        os.mkdir(path)
    sys.stdout = utils.Logger(path)

    if isinstance(source_dataset, list):
        input_dim = source_dataset[0].num_node_features
        output_dim = source_dataset[0].num_classes
    else:
        input_dim = source_dataset.num_node_features
        output_dim = source_dataset.num_classes

    model = models.directed_GNN_adv(input_dim, output_dim, args)
    model = model.to(device)
    best_mlp_model = models.MLPWithMLPClassifier(input_dim, output_dim, args).to(device)
    best_mlp_model.load_state_dict(torch.load(os.path.join(path, f'best_mlp_model_seed{seed}.pt')))
    scheduler, opt = utils.build_optimizer(args, model.parameters())

    epochs_train = []
    loss_src_train = []
    loss_src_valid = []
    loss_src_test = []
    loss_tgt_valid = []
    loss_tgt_test = []
    loss_dc_src = []
    loss_dc_tgt = []
    str_diff = []
    best_valid_score = 0
    best_epoch = 0
    rw_rec = 0
    epochs_plot = []
    acc_pseudo_list = []
    acc_tgt_val_list = []
    acc_tgt_test_list = []

    # Always use our epoch function so we get per-epoch agreed_mask for pseudo-label accuracy
    for epoch in range(args.epochs):
        model.train()
        loss, agreed_mask = train_one_epoch_with_noise(model, best_mlp_model, source_dataset, target_dataset, args, opt, scheduler, epoch)

        if (epoch + 1) % 1 == 0:
            epochs_train.append(epoch)
            epochs_plot.append(epoch)

            source_embed, target_embed, inter_report, loss_dict = evaluate(source_dataset, target_dataset, model)

            acc_tgt_val_list.append(inter_report['acc_tgt_valid'])
            acc_tgt_test_list.append(inter_report['acc_tgt_test'])
            acc_pseudo = compute_pseudo_label_accuracy(target_dataset, output_dim, agreed_mask)
            acc_pseudo_list.append(acc_pseudo)

            loss_dc_src.append(loss_dict['dc_loss_src'])
            loss_dc_tgt.append(loss_dict['dc_loss_tgt'])
            loss_src_train.append(loss_dict['loss_src_train'])
            loss_src_valid.append(loss_dict['loss_src_valid'])
            loss_src_test.append(loss_dict['loss_src_test'])
            loss_tgt_valid.append(loss_dict['loss_tgt_valid'])
            loss_tgt_test.append(loss_dict['loss_tgt_test'])

            if args.valid_data == "src":
                valid_score = inter_report['acc_src_valid']
            else:
                valid_score = inter_report['acc_tgt_valid']

            if valid_score > best_valid_score:
                best_epoch = epoch
                best_valid_score = valid_score
                best_model = model
                torch.save(model.state_dict(), path + '/best_valid_model_' + str(seed) + '.pt')

    if args.best_model == False:
        best_model = model
    else:
        best_model = models.directed_GNN_adv(input_dim, output_dim, args)
        best_model.load_state_dict(torch.load(path + '/best_valid_model_' + str(seed) + '.pt'))
        best_model = best_model.to(device)

    source_embed, target_embed, final_report, loss_dict = evaluate(source_dataset, target_dataset, best_model)

    plot_data = (epochs_plot, acc_tgt_val_list, acc_tgt_test_list, acc_pseudo_list)
    return final_report, plot_data


def main():
    # Parse our args first so they are not passed to main's parser
    our_parser = argparse.ArgumentParser()
    our_parser.add_argument('--noise_pct', type=float, default=0,
                            help='Percentage of agreed nodes (randomly chosen) to assign random pseudo-labels to; used for training')
    our_parser.add_argument('--fig_ext', type=str, default='png', help='Figure file extension (e.g. png, pdf)')
    our_args, rest = our_parser.parse_known_args()
    sys.argv = [sys.argv[0]] + rest

    # Match main.py so results are identical when noise_pct=0
    optimized_params = \
        {
            'epochs': 300,
            'opt_decay_step': 50,
            'opt_decay_rate': 0.8,
            "lr": 0.003,
            "alphamin": 1,
            "alphatimes": 1.5,
            "start_epoch": 0,
            "hidden_dim": 128,
            "conv_dim": 128,
            "cls_dim": 64,
            "rw_freq": 10,
            "h_threshold": 0.6,
            "K": 2
        }
    print(optimized_params)
    args = main_module.arg_parse()
    args.noise_pct = our_args.noise_pct
    args.fig_ext = our_args.fig_ext
    if args.gpu_ratio is not None:
        torch.cuda.set_per_process_memory_fraction(args.gpu_ratio)

    args.reweight = False
    if 'rw' in args.method:
        args.reweight = True
        args.rw_freq = optimized_params['rw_freq']
        args.start_epoch = optimized_params['start_epoch']

    args.lr = optimized_params['lr']
    args.opt_decay_rate = optimized_params['opt_decay_rate']
    args.opt_decay_step = optimized_params['opt_decay_step']
    args.hidden_dim = optimized_params['hidden_dim']
    args.conv_dim = optimized_params['conv_dim']
    args.cls_dim = optimized_params['cls_dim']
    args.alphamin = optimized_params['alphamin']
    args.alphatimes = optimized_params['alphatimes']
    args.epochs = optimized_params['epochs']
    # args.num_layers = optimized_params['num_layers']
    # args.dc_layers = optimized_params['dc_layers']
    # args.class_layers = optimized_params['class_layers']
    args.h_threshold = optimized_params['h_threshold']
    args.K = optimized_params['K']
    # args.dropout = optimized_params['dropout']

    print(args)
    num_seeds = args.seed
    # all_seeds = [1]
    all_seeds = [1, 3, 5, 6, 8]
    reports = []
    plot_data_list = []
    for seed in all_seeds:
        np.random.seed(seed)
        torch.manual_seed(seed)
        random.seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        if args.dataset == "Blog":
            source_dataset = datasets.load_data_from_mat("../dataset/Blog", args.src_name)
            datasets.adjust_graph_structure_fast_source(source_dataset, h_thresh=args.h_threshold)
            target_dataset = datasets.load_data_from_mat("../dataset/Blog", args.tgt_name)
        elif args.dataset == "Twitch":
            source_dataset = datasets.prepare_Twitch("../dataset/Twitch/", args.src_name)
            datasets.adjust_graph_structure_fast_source(source_dataset, h_thresh=args.h_threshold)
            target_dataset = datasets.prepare_Twitch("../dataset/Twitch/", args.tgt_name)
        elif args.dataset == "dblp_acm":
            source_dataset = datasets.prepare_dblp_acm("../dataset", args.src_name)
            datasets.adjust_graph_structure_fast_source(source_dataset, h_thresh=args.h_threshold)
            target_dataset = datasets.prepare_dblp_acm("../dataset", args.tgt_name)
        elif args.dataset == "Airport":
            source_dataset = datasets.prepare_airport("../dataset/Airport", args.src_name)
            target_dataset = datasets.prepare_airport("../dataset/Airport", args.tgt_name)

        target_dataset.y_hat_ = torch.full_like(target_dataset.y, -1)

        report_dict, plot_data = train(source_dataset, target_dataset, args, seed)
        reports.append(report_dict)
        plot_data_list.append((seed, plot_data))
        print('-' * 80), print('-' * 80), print(f'[Seed {seed} done]: ', json.dumps(report_dict, indent=4)), print(
            '-' * 80), print('-' * 80)

    # One 3x2 figure: one subplot per seed (up to 6)
    path = os.path.join("./", args.dir_name)
    fig, axes = plt.subplots(3, 2, figsize=(10, 10))
    axes_flat = axes.flat
    start_epoch = getattr(args, 'start_epoch', 0)
    for i, (seed, (epochs_plot, acc_tgt_val_list, acc_tgt_test_list, acc_pseudo_list)) in enumerate(plot_data_list):
        if i >= 6:
            break
        ax = axes_flat[i]
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Accuracy')
        ax.plot(epochs_plot, acc_tgt_val_list, label='Target (val)', color='C0')
        ax.plot(epochs_plot, acc_tgt_test_list, label='Target (test)', color='C2')
        x_pseudo = [e for e, a in zip(epochs_plot, acc_pseudo_list) if a is not None]
        y_pseudo = [a for a in acc_pseudo_list if a is not None]
        if x_pseudo:
            ax.plot(x_pseudo, y_pseudo, label='Pseudo-label (valid only)', color='C1')
        ax.axvline(x=start_epoch, color='gray', linestyle='--', linewidth=1, label='reweight start')

        # Mark best test acc with lines to axes and value
        best_idx = np.argmax(acc_tgt_test_list)
        best_epoch = epochs_plot[best_idx]
        best_acc = acc_tgt_test_list[best_idx]
        x_min, x_max = min(epochs_plot), max(epochs_plot)
        y_min = min(acc_tgt_val_list + acc_tgt_test_list)
        ax.hlines(best_acc, xmin=x_min, xmax=best_epoch, colors='C2', linestyles=':', linewidth=1)
        ax.vlines(best_epoch, ymin=y_min, ymax=best_acc, colors='C2', linestyles=':', linewidth=1)
        ax.scatter([best_epoch], [best_acc], color='C2', zorder=5, s=40, marker='o')
        ax.annotate(f'{best_acc * 100:.2f}%', xy=(best_epoch, best_acc), xytext=(5, 5), textcoords='offset points',
                    fontsize=9, color='C2')

        ax.legend()
        ax.set_title(f'seed {seed}')
    for j in range(len(plot_data_list), 6):
        axes_flat[j].set_visible(False)
    pct_str = f"{int(args.noise_pct)}" if args.noise_pct == int(args.noise_pct) else f"{args.noise_pct}"
    ext = args.fig_ext if args.fig_ext.startswith('.') else '.' + args.fig_ext.lstrip('.')
    fig.savefig(os.path.join(path, f'acc_curves_{pct_str}{ext}'), dpi=150, bbox_inches='tight')
    plt.close(fig)

    avg_report, avg_std_report = get_avg_std_report(reports)
    print(f'[All seeds done], Results: ', json.dumps(avg_std_report, indent=4))
    print('-' * 80), print('-' * 80), print('-' * 80), print('-' * 80)


if __name__ == '__main__':
    main()
