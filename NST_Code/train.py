import argparse
import os
import torch
from torch.utils.data import DataLoader
import torch.optim as optim
from pathlib import Path
from utils.utils import *
from utils.models import *
from tqdm import tqdm
from torchvision.utils import save_image

BASE_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = BASE_DIR.parent.parent

DEFAULT_CONTENT_DIR = (
    WORKSPACE_DIR / 'test2017' / 'test2017'
    if (WORKSPACE_DIR / 'test2017' / 'test2017').exists()
    else BASE_DIR / 'content_data'
)
DEFAULT_STYLE_DIR = (
    WORKSPACE_DIR / 'train_3'
    if (WORKSPACE_DIR / 'train_3').exists()
    else BASE_DIR / 'style_data'
)
DEFAULT_VGG_PATH = BASE_DIR / 'vgg_normalised.pth'


def parse_arguments():
    parser = argparse.ArgumentParser()

    parser.add_argument('--content_dir', type=str, default=str(DEFAULT_CONTENT_DIR),
                        help='Location of content dataset')
    parser.add_argument('--style_dir', type=str, default=str(DEFAULT_STYLE_DIR),
                        help='Location of style dataset')
    parser.add_argument('--vgg', type=str, default=str(DEFAULT_VGG_PATH),
                        help='Location of pre-trained VGG')
    parser.add_argument('--experiment', type=str, default='final_exp',
                        help='Name of experiment')
    
    parser.add_argument('--final_size', type=int, default=256,
                        help='Size of final image')
    parser.add_argument('--content_size', type=int, default=512,
                        help='Size of content image')
    parser.add_argument('--style_size', type=int, default=512,
                        help='Size of style image')
    parser.add_argument('--crop', action='store_true', default=True,
                        help='Crop image')
    
    parser.add_argument('--batch_size', type=int, default=4,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--lr_decay', type=float, default=5e-5,
                        help='Learning rate decay')
    
    parser.add_argument('--epochs', type=int, default=1,
                        help='Number of epochs')
    
    parser.add_argument('--content_weight', type=float, default=1.0,
                        help='Content weight')
    parser.add_argument('--style_weight', type=float, default=5,
                        help='Style weight')
    
    parser.add_argument('--log_interval', type=int, default=1,
                        help='Log interval')
    
    parser.add_argument('--save_interval', type=int, default=2,
                        help='Save interval')
    
    parser.add_argument('--resume', action='store_true', default=False,
                        help='Resume training')
    
    parser.add_argument('--decoder_path', type=str, default=None,
                        help='Path to decoder checkpoint')
    
    parser.add_argument('--optimizer_path', type=str, default=None,
                        help='Path to optimizer checkpoint')

    parser.add_argument('--max_iters', type=int, default=0,
                        help='Maximum iterations per epoch (0 = full dataset)')

    parser.add_argument('--num_workers', type=int, default=0,
                        help='DataLoader worker processes (0 recommended on Windows CPU)')

    return parser.parse_args()


def main():
    args = parse_arguments()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_pin_memory = device.type == "cuda"
    save_dir = BASE_DIR / 'experiment' / args.experiment
    save_dir.mkdir(exist_ok=True, parents=True)

    print(f'Using device: {device}')
    print(f'Content dir: {args.content_dir}')
    print(f'Style dir:   {args.style_dir}')
    print(f'VGG path:    {args.vgg}')
    print(f'Save dir:    {save_dir}')

    #Save argument values
    with open(save_dir / 'args.txt', 'w') as args_file:
        for key, value in vars(args).items():
            args_file.write(f'{key}: {value}\n')

    content_transform = get_transform(args.content_size, args.crop, args.final_size)
    style_transform = get_transform(args.style_size, args.crop, args.final_size)

    content_dataset = ImageFolderDataset(args.content_dir, content_transform)
    style_dateset = ImageFolderDataset(args.style_dir, style_transform)

    content_dataloader = DataLoader(content_dataset,
                                    batch_size=args.batch_size,
                                    shuffle=True,
                                    num_workers=args.num_workers,
                                    pin_memory=use_pin_memory,
                                    drop_last=True)
    style_dataloader = DataLoader(style_dateset,
                                  batch_size=args.batch_size,
                                  shuffle=True,
                                  num_workers=args.num_workers,
                                  pin_memory=use_pin_memory,
                                  drop_last=True)

    print('Number of batches in content dataset: ', len(content_dataloader))
    print('Number of batches in style dataset: ', len(style_dataloader))

    encoder = VGGEncoder(args.vgg, map_location=device).to(device)
    decoder = Decoder().to(device)

    optimizer = optim.Adam(decoder.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda epoch: 1.0 / (1.0 + args.lr_decay * epoch)
    )

    if args.resume:
        if args.decoder_path:
            decoder.load_state_dict(torch.load(args.decoder_path, map_location=device, weights_only=False))
        if args.optimizer_path:
            optimizer.load_state_dict(torch.load(args.optimizer_path, map_location=device, weights_only=False))

    print('Training...')

    mse_loss = torch.nn.MSELoss()

    encoder.eval()

    for epoch in range(args.epochs):
        total_batches = min(len(content_dataloader), len(style_dataloader))
        if args.max_iters > 0:
            total_batches = min(total_batches, args.max_iters)

        progress_bar = tqdm(zip(content_dataloader, style_dataloader),
                            total=total_batches)

        running_loss = 0.0
        running_closs = 0.0
        running_sloss = 0.0
        num_steps = 0

        for step, (content_batch, style_batch) in enumerate(progress_bar):
            if args.max_iters > 0 and step >= args.max_iters:
                break

            content_batch = content_batch.to(device)
            style_batch = style_batch.to(device)

            with torch.no_grad():
                c_feats = encoder(content_batch)
                s_feats = encoder(style_batch)
                t = adaptive_instance_normalization(c_feats[-1], s_feats[-1])

            g = decoder(t)
            g_feats = encoder(g)

            loss_c = mse_loss(g_feats[-1], t) * args.content_weight

            loss_s = 0
            for g_f, s_f in zip(g_feats, s_feats):
                g_mean, g_std = calc_mean_std(g_f)
                s_mean, s_std = calc_mean_std(s_f)
                loss_s += mse_loss(g_mean, s_mean) + mse_loss(g_std, s_std)

            loss_s = loss_s * args.style_weight

            loss = loss_c + loss_s

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            progress_bar.set_description(f'Loss:{loss.item():.4f}, Content: {loss_c.item():.4f}, Style: {loss_s.item():.4f}')

            running_loss += loss.item()
            running_closs += loss_c.item()
            running_sloss += loss_s.item()
            num_steps += 1

        scheduler.step()

        if num_steps > 0:
            running_loss /= num_steps
            running_closs /= num_steps
            running_sloss /= num_steps

        if (epoch + 1) % args.log_interval == 0:
            tqdm.write(f'Epoch {epoch+1}: Loss:{running_loss:.4f}, Content Loss: {running_closs:.4f}, Style Loss: {running_sloss:.4f}')

        if (epoch + 1) % args.save_interval == 0:
            torch.save(decoder.state_dict(), save_dir / f'decoder_{epoch+1}.pth')
            torch.save(optimizer.state_dict(), save_dir / f'optimizer_{epoch+1}.pth')

            with torch.no_grad():
                output = torch.cat([content_batch, style_batch, g], dim=0)
                save_image(output, save_dir / f'output_{epoch+1}.png', nrow=args.batch_size)

    final_decoder_path = save_dir / 'decoder_final.pth'
    torch.save(decoder.state_dict(), final_decoder_path)
    print(f'Saved final decoder checkpoint to: {final_decoder_path}')




if __name__ == '__main__':
    main()