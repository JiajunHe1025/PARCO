# predict on the test-ne set
torchrun main.py evaluate --char_dict /data/CopyNE/data_to_upload/aishell_vocab/char.vocab \
                     --add_context \
                     --att_type simpleatt \
                     --add_copy_loss \
                     --config conf/parco-conformer.yaml \
                     --input /data/CopyNE/data_to_upload/aishell_dataset/test_addne.json \
                     --test_ne_dict /data/CopyNE/data_to_upload/aishell_vocab/test_ne.vocab \
                     --path exp/parco_aishell_beta1_conformer_notone/ \
                     --res test-addne-parco-conformer-notone-cl.pred \
                     --decode_mode copy_attention \
                     --copy_threshold 0.9 \
                     --batch_size 256 \
                     --beam_size 10 \
                     --use_avg \
                     --use_phn \
                     --lang CN \
                     --use_cl \
                     --phn_dict data_to_upload/aishell_vocab/phn_no_tone.vocab

# compute CER and NE-CER
# 先用 /home/z44536r/codes/CASR/CopyNE/data_to_upload/aishell_dataset/txt_gen.py 生成test-ne.text
# ./compute-necer.sh data_to_upload/aishell_dataset/test-ne.text test-ne.pred.asr