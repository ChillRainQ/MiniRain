"""Score RainPocket SFT checkpoints with lm-eval and the training chat template."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from lm_eval.models.huggingface import HFLM
from lm_eval.models.utils_hf import stop_sequences_criteria

from bench.lm_eval_pretrain import build_parser, evaluate_checkpoints, parse_args
from cli.eval import tokenize_chat_prefix


class SftHarness(HFLM):
    def tok_batch_encode(self, strings, padding_side='left', left_truncate_len=None, truncation=False):
        ids = []
        for prompt in strings:
            if prompt and prompt[-1].isspace():
                tokens = tokenize_chat_prefix(self.tokenizer, prompt)['input_ids'][0].tolist()
            else:
                tokens = self.tok_encode(prompt, add_special_tokens=False)
            ids.append(tokens[-left_truncate_len:] if left_truncate_len else tokens)
        batch = self.tokenizer.pad({'input_ids': ids}, padding=True, padding_side=padding_side,
                                   return_attention_mask=True, return_tensors='pt')
        return batch['input_ids'], batch['attention_mask']

    @torch.inference_mode()
    def _model_generate(self, context, max_length, stop, **generation_kwargs):
        if not generation_kwargs.setdefault('do_sample', False):
            generation_kwargs.pop('temperature', None)
        generation_kwargs.setdefault('use_cache', True)
        generation_kwargs.setdefault('pad_token_id', self.tokenizer.pad_token_id)
        generation_kwargs.setdefault('eos_token_id', self.tokenizer.eos_token_id)
        stopping_criteria = stop_sequences_criteria(self.tokenizer, stop, context.shape[1], context.shape[0])
        return self.model.generate_hf(
            inputs=context, max_new_tokens=max_length - context.shape[1],
            stopping_criteria=stopping_criteria, **generation_kwargs,
        )


def main():
    parser = build_parser(__doc__, default_tasks=['ifeval'])
    parser.add_argument('--open-thinking', action='store_true', help='Let RainPocket generate the thinking block')
    parser.add_argument('--max-new-tokens', type=int, help='Override the task generation token limit')
    args = parse_args(parser)
    if args.max_new_tokens is not None and args.max_new_tokens < 1:
        parser.error('--max-new-tokens must be positive')

    generation_kwargs = {'do_sample': False}
    if args.max_new_tokens is not None:
        generation_kwargs['max_gen_toks'] = args.max_new_tokens
    evaluate_checkpoints(
        args, harness_class=SftHarness, chat=True,
        harness_kwargs={'chat_template_args': {'open_thinking': args.open_thinking},
                        'think_end_token': '</think>' if args.open_thinking else None},
        generation_kwargs=generation_kwargs,
    )


if __name__ == '__main__':
    main()
