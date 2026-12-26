const T = [['balance','The balance'],['silence','Twelve seconds'],['twelve','Twelve views'],['library','The locked jars'],['verdict','The verdict'],['causes','The causes'],['single','One lead'],['seizures','Real seizures']];
export const chapters = E => T.map(([id, name]) => ({ id, name, seconds: 10, html: `<h2>${name} <em>placeholder</em></h2><p>placeholder</p>` }));
export const after = E => '<section id="read"></section><section id="proof"></section>';
