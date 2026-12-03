import torch
import torch.nn as nn

TASKS = ['LID', 'MLI', 'POS', 'NER']
CLASSES = {'LID': 3, 'MLI': 2, 'POS': 14, 'NER': 10}
CFG = {'dropout': 0.0}

class SharedMultitaskXLMR(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder=encoder
        h=encoder.config.hidden_size
        self.dropout=nn.Dropout(CFG['dropout'])
        self.token_heads=nn.ModuleDict({t:nn.Linear(h,CLASSES[t]) for t in TASKS if t!='MLI'})
        self.mli_head=nn.Sequential(nn.Dropout(.1),nn.Linear(h,h),nn.Tanh(),nn.Dropout(.1),nn.Linear(h,2))
        for head in (self.token_heads,self.mli_head):
            for m in head.modules():
                if isinstance(m,nn.Linear):
                    nn.init.normal_(m.weight,std=encoder.config.initializer_range)
                    nn.init.zeros_(m.bias)
    def forward(self,input_ids,attention_mask,task):
        h=self.encoder(input_ids=input_ids,attention_mask=attention_mask,return_dict=True).last_hidden_state
        return self.mli_head(h[:,0,:]) if task=='MLI' else self.token_heads[task](self.dropout(h))
