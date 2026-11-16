import {chromium,expect} from '@playwright/test';
import fs from 'node:fs/promises';
const b=await chromium.launch({channel:'msedge',headless:true});
const p=await b.newPage({viewport:{width:1600,height:1000}});const errors=[];p.on('pageerror',e=>errors.push(e.message));
try{
await p.goto('http://127.0.0.1:8876');await p.getByRole('button',{name:'保留领域信息',exact:true}).click();
await expect(p.locator('.runtime-node')).toHaveCount(5);
await p.waitForTimeout(400);await p.screenshot({path:'../../reports/model_atlas/runtime-overview.png'});
await p.locator('.runtime-node').filter({hasText:'计算对数概率'}).dblclick();
await expect(p.locator('.runtime-node')).toHaveCount(2);
await p.locator('.runtime-node').filter({hasText:'按真实标签计算'}).click();
await expect(p.locator('.runtime-detail')).toContainText('d：源域标签');
await expect(p.locator('.runtime-detail')).toContainText('计算结果');
await p.screenshot({path:'../../reports/model_atlas/runtime-loss-detail.png'});
await p.locator('.runtime-detail .tensor-card button').first().click();
await expect(p.locator('.runtime-detail')).toContainText('计算对数概率');
await p.getByRole('combobox',{name:'执行场景'}).selectOption('无有效配对');
await p.getByRole('button',{name:'全部执行（含配对/统计）',exact:true}).click();
await expect(p.locator('.runtime-node').first()).toBeVisible();
expect(await p.locator('.runtime-node').count()).toBeLessThanOrEqual(8);
await p.setViewportSize({width:390,height:844});await p.screenshot({path:'../../reports/model_atlas/runtime-mobile.png',fullPage:true});
expect(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth)).toBeTruthy();
const model=await(await p.request.get('http://127.0.0.1:8876/api/model')).json();const status=await(await p.request.get('http://127.0.0.1:8876/api/status')).json();
await p.route('**/api/status',r=>r.fulfill({json:{...status,generated_at:'runtime-review-test'}}));await p.route('**/api/model',r=>r.fulfill({json:{...model,status:'review_required'}}));
await expect(p.locator('.notice')).toContainText('继续展示新执行记录');await expect(p.locator('.runtime-node').first()).toBeVisible();
expect(errors).toEqual([]);await fs.writeFile('../../reports/model_atlas/runtime_ui_tests.json',JSON.stringify({passed:true,checks:['readable five-step loss overview','drill into actual CE primitives','label values','upstream navigation','scenario switch','eight-node page limit','mobile width','new semantics retain trace','no browser errors']},null,2));console.log('PASS runtime UI');
}finally{await b.close()}
