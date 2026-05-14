import argparse


def args_parser():
    parser = argparse.ArgumentParser()

    # Dataset and federation settings.
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--dataset', type=str, default='foxconn')
    parser.add_argument('--load', type=str, default='al7075')
    parser.add_argument('--cond', type=str, default='8000rpm')
    parser.add_argument('--num_classes', type=int, default=4)
    parser.add_argument('--num_clients', type=int, default=4)
    parser.add_argument('--num_rounds', type=int, default=50)
    parser.add_argument('--number', type=int, default=100)
    parser.add_argument('--num_epochs_local_training', type=int, default=4)
    parser.add_argument('--batch_size_local_training', type=int, default=16)

    # DG-FL server-side optimization.
    parser.add_argument('--server_epoch', type=int, default=10)
    parser.add_argument('--match_epoch', type=int, default=10)
    parser.add_argument('--crt_epoch', type=int, default=10)
    parser.add_argument('--batch_real', type=int, default=16)
    parser.add_argument('--num_of_feature', type=int, default=100)
    parser.add_argument('--lr_feature', type=float, default=0.1, help='learning rate for balanced-feature optimization')
    parser.add_argument('--lr_net', type=float, default=0.01, help='learning rate for classifier recalibration')
    parser.add_argument('--loss_alpha', type=float, default=0.5, help='weight for gradient-alignment loss in DG-FL')
    parser.add_argument('--batch_size_test', type=int, default=100)
    parser.add_argument('--lr_local_training', type=float, default=0.01)
    parser.add_argument('--device', type=str, default='cuda:0')

    # Long-tail and cross-client heterogeneity controls.
    parser.add_argument('--alpha', type=float, default=50)
    parser.add_argument('--beta', type=float, default=50)

    # Data and optimization settings.
    parser.add_argument('--dis_metric', type=str, default='ours', help='distance metric')
    parser.add_argument('--data_path', type=str, default='dataset_thesis\\foxconn_chapter2.npy')
    parser.add_argument('--train_number', type=int, default=100)
    parser.add_argument('--valid_number', type=int, default=50)
    parser.add_argument('--test_number', type=int, default=100)
    parser.add_argument('--max_samples', type=int, default=100)
    parser.add_argument('--train_type', type=str, default='fedavg')
    parser.add_argument('--mu', type=float, default=0.01)
    parser.add_argument('--save_dir', type=str, default='chapter3_DG_FL')

    # Reviewer-response experiments.
    parser.add_argument('--client_fraction', type=float, default=1.0)
    parser.add_argument('--local_epoch_jitter', type=float, default=0.0)
    parser.add_argument('--label_noise_rate', type=float, default=0.0)
    parser.add_argument('--feature_noise_std', type=float, default=0.0)
    parser.add_argument('--adversarial_ratio', type=float, default=0.0)
    parser.add_argument('--adversarial_attack', type=str, default='sign_flip')
    parser.add_argument('--adversarial_scale', type=float, default=5.0)
    parser.add_argument('--disable_gradient_matching', action='store_true')
    parser.add_argument('--disable_classifier_recalibration', action='store_true')

    return parser.parse_args()
