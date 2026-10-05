// GET /api/web/models/job?id=<uuid>: conversion progress; advancing to publish when the converter has finished.
import {waitUntil} from '@vercel/functions';
import {route, json, converter} from '../../../server/context.js';
import {publicJob} from '../../../server/convert.js';

export const GET = route(async request => json(200, {job: publicJob(await converter.poll(new URL(request.url).searchParams.get('id'), {waitUntil}))}));
